#include "Model/Tokenization/Tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void PrintUsage(std::ostream& output) {
    output << "Usage:\n"
           << "  TokenizerTool train --input <corpus> --output <tokenizer>"
              " [--vocabulary-size <n>] [--minimum-frequency <n>]\n"
           << "  TokenizerTool inspect <tokenizer>\n"
           << "  TokenizerTool encode <tokenizer> <text>\n"
           << "  TokenizerTool decode <tokenizer> <id,id,...>\n"
           << "  TokenizerTool --help\n";
}

template <typename T>
bool ParseUnsignedDecimal(std::string_view text, T& value) {
    if (text.empty()) {
        return false;
    }
    constexpr auto kMaximum = std::numeric_limits<T>::max();
    T result = 0;
    for (const char character : text) {
        if (character < '0' || character > '9') {
            return false;
        }
        const T digit = static_cast<T>(character - '0');
        if (result > (kMaximum - digit) / static_cast<T>(10)) {
            return false;
        }
        result = static_cast<T>(result * static_cast<T>(10) + digit);
    }
    value = result;
    return true;
}

bool ReadWholeFile(const std::string& path, std::string& content) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    content.assign((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
    return !file.bad();
}

std::string EscapeToken(std::string_view token) {
    constexpr char kHexDigits[] = "0123456789abcdef";
    std::string output;
    output.push_back('"');
    for (const char character : token) {
        const unsigned char byte = static_cast<unsigned char>(character);
        if (byte == static_cast<unsigned char>('"') ||
            byte == static_cast<unsigned char>('\\')) {
            output.push_back('\\');
            output.push_back(static_cast<char>(byte));
        } else if (byte >= 0x20U && byte <= 0x7EU) {
            output.push_back(static_cast<char>(byte));
        } else {
            output.append("\\x");
            output.push_back(kHexDigits[byte >> 4U]);
            output.push_back(kHexDigits[byte & 0x0FU]);
        }
    }
    output.push_back('"');
    return output;
}

int TrainCommand(const std::vector<std::string>& arguments) {
    std::string inputPath;
    std::string outputPath;
    alaitake::TokenizerTrainingOptions options;

    for (std::size_t index = 2; index < arguments.size(); ++index) {
        const std::string& flag = arguments[index];
        if (index + 1U >= arguments.size()) {
            std::cerr << "Error: missing value for " << flag << "\n";
            return 1;
        }
        const std::string& value = arguments[++index];
        if (flag == "--input") {
            inputPath = value;
        } else if (flag == "--output") {
            outputPath = value;
        } else if (flag == "--vocabulary-size") {
            if (!ParseUnsignedDecimal(value, options.vocabularySize)) {
                std::cerr << "Error: invalid vocabulary size: " << value << "\n";
                return 1;
            }
        } else if (flag == "--minimum-frequency") {
            if (!ParseUnsignedDecimal(value, options.minimumPairFrequency)) {
                std::cerr << "Error: invalid minimum frequency: " << value << "\n";
                return 1;
            }
        } else {
            std::cerr << "Error: unknown option: " << flag << "\n";
            return 1;
        }
    }

    if (inputPath.empty() || outputPath.empty()) {
        std::cerr << "Error: train requires --input and --output\n";
        return 1;
    }

    std::string corpus;
    if (!ReadWholeFile(inputPath, corpus)) {
        std::cerr << "Error: unable to read corpus: " << inputPath << "\n";
        return 1;
    }

    alaitake::Result<alaitake::Tokenizer> trained =
        alaitake::Tokenizer::TrainByteLevelBpe(corpus, options);
    if (!trained) {
        std::cerr << "Error: " << trained.Error().ToString() << "\n";
        return 1;
    }
    const alaitake::Status saveStatus = trained.Value().Save(outputPath);
    if (!saveStatus) {
        std::cerr << "Error: " << saveStatus.ToString() << "\n";
        return 1;
    }

    std::cout << "Saved tokenizer to " << outputPath << "\n"
              << "Vocabulary size: " << trained.Value().GetVocabulary().Size()
              << "\nMerges: " << trained.Value().GetMerges().size() << "\n";
    return 0;
}

int InspectCommand(const std::vector<std::string>& arguments) {
    if (arguments.size() != 3U) {
        std::cerr << "Error: inspect requires a tokenizer path\n";
        return 1;
    }
    alaitake::Result<alaitake::Tokenizer> loaded =
        alaitake::Tokenizer::Load(arguments[2]);
    if (!loaded) {
        std::cerr << "Error: " << loaded.Error().ToString() << "\n";
        return 1;
    }
    const alaitake::Tokenizer& tokenizer = loaded.Value();
    const alaitake::Vocabulary& vocabulary = tokenizer.GetVocabulary();

    std::cout << "Vocabulary size: " << vocabulary.Size() << "\n"
              << "Merges: " << tokenizer.GetMerges().size() << "\n"
              << "Special tokens:\n";
    for (std::size_t index = 0; index < alaitake::SpecialTokenCount; ++index) {
        const alaitake::SpecialToken special =
            static_cast<alaitake::SpecialToken>(index);
        const alaitake::TokenId id = vocabulary.SpecialTokenId(special);
        const alaitake::Result<std::string_view> text = vocabulary.TokenForId(id);
        if (!text) {
            std::cerr << "Error: " << text.Error().ToString() << "\n";
            return 1;
        }
        std::cout << "  " << alaitake::SpecialTokenName(special) << ": id=" << id
                  << " text=" << EscapeToken(text.Value()) << "\n";
    }

    std::cout << "Tokens:\n";
    for (const alaitake::VocabularyEntry& entry : vocabulary.Entries()) {
        std::cout << "  id=" << entry.id << " "
                  << (entry.isSpecial ? "special" : "regular") << " "
                  << EscapeToken(entry.text) << "\n";
    }

    std::cout << "Merges:\n";
    const std::vector<alaitake::BpeMerge>& merges = tokenizer.GetMerges();
    for (std::size_t index = 0; index < merges.size(); ++index) {
        const alaitake::BpeMerge& merge = merges[index];
        const alaitake::Result<std::string_view> mergedText =
            vocabulary.TokenForId(merge.merged);
        if (!mergedText) {
            std::cerr << "Error: " << mergedText.Error().ToString() << "\n";
            return 1;
        }
        std::cout << "  rank=" << index << " " << merge.left << " " << merge.right
                  << " -> " << merge.merged << " "
                  << EscapeToken(mergedText.Value()) << "\n";
    }
    return 0;
}

int EncodeCommand(const std::vector<std::string>& arguments) {
    if (arguments.size() != 4U) {
        std::cerr << "Error: encode requires a tokenizer path and text\n";
        return 1;
    }
    alaitake::Result<alaitake::Tokenizer> loaded =
        alaitake::Tokenizer::Load(arguments[2]);
    if (!loaded) {
        std::cerr << "Error: " << loaded.Error().ToString() << "\n";
        return 1;
    }
    alaitake::Result<std::vector<alaitake::TokenId>> encoded =
        loaded.Value().Encode(arguments[3]);
    if (!encoded) {
        std::cerr << "Error: " << encoded.Error().ToString() << "\n";
        return 1;
    }
    for (std::size_t index = 0; index < encoded.Value().size(); ++index) {
        if (index > 0U) {
            std::cout << ' ';
        }
        std::cout << encoded.Value()[index];
    }
    std::cout << "\n";
    return 0;
}

int DecodeCommand(const std::vector<std::string>& arguments) {
    if (arguments.size() != 4U) {
        std::cerr << "Error: decode requires a tokenizer path and comma-separated IDs\n";
        return 1;
    }
    alaitake::Result<alaitake::Tokenizer> loaded =
        alaitake::Tokenizer::Load(arguments[2]);
    if (!loaded) {
        std::cerr << "Error: " << loaded.Error().ToString() << "\n";
        return 1;
    }

    std::vector<alaitake::TokenId> ids;
    const std::string& idList = arguments[3];
    if (!idList.empty()) {
        std::size_t start = 0;
        while (start <= idList.size()) {
            const std::size_t comma = idList.find(',', start);
            const std::size_t length =
                comma == std::string::npos ? idList.size() - start : comma - start;
            alaitake::TokenId id = 0;
            if (!ParseUnsignedDecimal(
                    std::string_view(idList).substr(start, length), id)) {
                std::cerr << "Error: invalid token ID list\n";
                return 1;
            }
            ids.push_back(id);
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1U;
        }
    }

    alaitake::Result<std::string> decoded = loaded.Value().Decode(ids);
    if (!decoded) {
        std::cerr << "Error: " << decoded.Error().ToString() << "\n";
        return 1;
    }
    std::cout.write(decoded.Value().data(),
                    static_cast<std::streamsize>(decoded.Value().size()));
    std::cout << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> arguments;
    arguments.reserve(static_cast<std::size_t>(argc));
    for (int index = 0; index < argc; ++index) {
        arguments.emplace_back(argv[index]);
    }

    if (arguments.size() < 2U || arguments[1] == "--help" ||
        arguments[1] == "-h") {
        PrintUsage(arguments.size() < 2U ? std::cerr : std::cout);
        return arguments.size() < 2U ? 1 : 0;
    }

    const std::string& command = arguments[1];
    if (command == "train") {
        return TrainCommand(arguments);
    }
    if (command == "inspect") {
        return InspectCommand(arguments);
    }
    if (command == "encode") {
        return EncodeCommand(arguments);
    }
    if (command == "decode") {
        return DecodeCommand(arguments);
    }

    std::cerr << "Error: unknown command: " << command << "\n";
    PrintUsage(std::cerr);
    return 1;
}
