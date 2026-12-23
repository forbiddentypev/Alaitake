#include "Model/Tokenization/Tokenizer.h"
#include "Model/Tokenization/Vocabulary.h"
#include "Tests/TestHarness.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

alaitake::TokenizerTrainingOptions BaseOptions() {
    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = alaitake::ByteLevelBaseVocabularySize;
    options.minimumPairFrequency = 2;
    return options;
}

template <typename T>
T RequireResult(alaitake::Result<T> result) {
    if (!result) {
        throw std::runtime_error("Test setup failed: " + result.Error().ToString());
    }
    return std::move(result).Value();
}

void RequireOk(const alaitake::Status& status) {
    if (!status) {
        throw std::runtime_error("Test setup failed: " + status.ToString());
    }
}

alaitake::Vocabulary MakeFullVocabulary() {
    alaitake::Vocabulary vocabulary =
        RequireResult(alaitake::Vocabulary::Create());
    for (std::size_t byte = 0; byte < 256U; ++byte) {
        std::string token(1U, static_cast<char>(byte));
        RequireOk(vocabulary.AddToken(std::move(token)));
    }
    return vocabulary;
}

alaitake::Tokenizer MakeBaseTokenizer() {
    return RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe("seed", BaseOptions()));
}

std::string TempFilePath(std::string_view name) {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        (std::string("alaitake-") + std::string(name));
    return path.string();
}

void RemoveFile(const std::string& path) {
    std::error_code error;
    std::filesystem::remove(path, error);
}

void WriteTestFile(const std::string& path, std::string_view content) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("Test setup failed: unable to write " + path);
    }
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!file) {
        throw std::runtime_error("Test setup failed: unable to write " + path);
    }
}

bool SameVocabulary(const alaitake::Vocabulary& left,
                    const alaitake::Vocabulary& right) {
    if (left.Size() != right.Size()) {
        return false;
    }
    const std::vector<alaitake::VocabularyEntry>& leftEntries = left.Entries();
    const std::vector<alaitake::VocabularyEntry>& rightEntries = right.Entries();
    for (std::size_t index = 0; index < leftEntries.size(); ++index) {
        if (leftEntries[index].id != rightEntries[index].id ||
            leftEntries[index].text != rightEntries[index].text ||
            leftEntries[index].isSpecial != rightEntries[index].isSpecial) {
            return false;
        }
    }
    return true;
}

bool SameMerges(const std::vector<alaitake::BpeMerge>& left,
                const std::vector<alaitake::BpeMerge>& right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (left[index].left != right[index].left ||
            left[index].right != right[index].right ||
            left[index].merged != right[index].merged) {
            return false;
        }
    }
    return true;
}

ALAITAKE_TEST_CASE(VocabularyMapsTokensAndValidatesInputs) {
    alaitake::Vocabulary vocabulary =
        RequireResult(alaitake::Vocabulary::Create());

    ALAITAKE_EXPECT_EQ(vocabulary.Size(), std::size_t{4});
    ALAITAKE_EXPECT_EQ(vocabulary.SpecialTokenId(alaitake::SpecialToken::Pad),
                       alaitake::TokenId{0});
    ALAITAKE_EXPECT_EQ(vocabulary.SpecialTokenId(alaitake::SpecialToken::Bos),
                       alaitake::TokenId{1});
    ALAITAKE_EXPECT_EQ(vocabulary.SpecialTokenId(alaitake::SpecialToken::Eos),
                       alaitake::TokenId{2});
    ALAITAKE_EXPECT_EQ(vocabulary.SpecialTokenId(alaitake::SpecialToken::Unk),
                       alaitake::TokenId{3});
    ALAITAKE_EXPECT_TRUE(vocabulary.IsSpecialToken(0));
    ALAITAKE_EXPECT_TRUE(vocabulary.IsSpecialToken(3));
    ALAITAKE_EXPECT_FALSE(vocabulary.IsSpecialToken(4));
    ALAITAKE_EXPECT_EQ(RequireResult(vocabulary.TokenForId(0)),
                       std::string_view("<pad>"));
    ALAITAKE_EXPECT_EQ(RequireResult(vocabulary.TokenForId(3)),
                       std::string_view("<unk>"));
    ALAITAKE_EXPECT_TRUE(vocabulary.ContainsToken("<bos>"));
    ALAITAKE_EXPECT_TRUE(vocabulary.ContainsId(3));
    ALAITAKE_EXPECT_FALSE(vocabulary.ContainsId(4));

    RequireOk(vocabulary.AddToken("hello"));
    ALAITAKE_EXPECT_EQ(vocabulary.Size(), std::size_t{5});
    ALAITAKE_EXPECT_EQ(RequireResult(vocabulary.IdForToken("hello")),
                       alaitake::TokenId{4});
    ALAITAKE_EXPECT_EQ(RequireResult(vocabulary.TokenForId(4)),
                       std::string_view("hello"));
    ALAITAKE_EXPECT_FALSE(vocabulary.IsSpecialToken(4));
    ALAITAKE_EXPECT_TRUE(vocabulary.ContainsToken("hello"));

    const alaitake::Status duplicate = vocabulary.AddToken("hello");
    ALAITAKE_EXPECT_FALSE(duplicate.IsOk());
    ALAITAKE_EXPECT_EQ(duplicate.Code(), alaitake::ErrorCode::InvalidArgument);
    ALAITAKE_EXPECT_EQ(vocabulary.Size(), std::size_t{5});

    const alaitake::Status reservedDuplicate = vocabulary.AddToken("<pad>");
    ALAITAKE_EXPECT_FALSE(reservedDuplicate.IsOk());
    ALAITAKE_EXPECT_EQ(reservedDuplicate.Code(),
                       alaitake::ErrorCode::InvalidArgument);

    const alaitake::Status empty = vocabulary.AddToken("");
    ALAITAKE_EXPECT_FALSE(empty.IsOk());
    ALAITAKE_EXPECT_EQ(empty.Code(), alaitake::ErrorCode::InvalidArgument);

    std::string nulToken(1U, '\0');
    RequireOk(vocabulary.AddToken(nulToken));
    ALAITAKE_EXPECT_EQ(vocabulary.Size(), std::size_t{6});
    const std::string_view nulView(nulToken);
    ALAITAKE_EXPECT_TRUE(vocabulary.ContainsToken(nulView));
    ALAITAKE_EXPECT_EQ(RequireResult(vocabulary.IdForToken(nulView)),
                       alaitake::TokenId{5});
    const std::string_view storedNul =
        RequireResult(vocabulary.TokenForId(5));
    ALAITAKE_EXPECT_EQ(storedNul.size(), std::size_t{1});
    ALAITAKE_EXPECT_EQ(storedNul[0], '\0');

    const alaitake::Result<alaitake::TokenId> missing =
        vocabulary.IdForToken("missing");
    ALAITAKE_EXPECT_FALSE(missing.IsOk());
    ALAITAKE_EXPECT_EQ(missing.Error().Code(), alaitake::ErrorCode::NotFound);

    const alaitake::Result<std::string_view> badId =
        vocabulary.TokenForId(99);
    ALAITAKE_EXPECT_FALSE(badId.IsOk());
    ALAITAKE_EXPECT_EQ(badId.Error().Code(), alaitake::ErrorCode::NotFound);

    const alaitake::Result<std::string_view> invalidId =
        vocabulary.TokenForId(alaitake::InvalidTokenId);
    ALAITAKE_EXPECT_FALSE(invalidId.IsOk());
    ALAITAKE_EXPECT_EQ(invalidId.Error().Code(),
                       alaitake::ErrorCode::NotFound);
}

ALAITAKE_TEST_CASE(VocabularySerializesLoadsAndRejectsMalformedData) {
    const std::string rawToken("a\0b\xff\n", 5U);
    alaitake::Vocabulary vocabulary =
        RequireResult(alaitake::Vocabulary::Create());
    RequireOk(vocabulary.AddToken("hello"));
    RequireOk(vocabulary.AddToken("你好"));
    RequireOk(vocabulary.AddToken(rawToken));

    const std::string serialized = vocabulary.Serialize();
    alaitake::Result<alaitake::Vocabulary> deserialized =
        alaitake::Vocabulary::Deserialize(serialized);
    ALAITAKE_EXPECT_TRUE(deserialized.IsOk());
    if (deserialized) {
        ALAITAKE_EXPECT_TRUE(
            SameVocabulary(deserialized.Value(), vocabulary));
        ALAITAKE_EXPECT_TRUE(
            deserialized.Value().ContainsToken(rawToken));
    }

    const std::string path = TempFilePath("vocabulary-roundtrip.ala");
    RemoveFile(path);
    const alaitake::Status saveStatus = vocabulary.Save(path);
    ALAITAKE_EXPECT_TRUE(saveStatus.IsOk());
    alaitake::Result<alaitake::Vocabulary> loaded =
        alaitake::Vocabulary::Load(path);
    ALAITAKE_EXPECT_TRUE(loaded.IsOk());
    if (loaded) {
        ALAITAKE_EXPECT_TRUE(SameVocabulary(loaded.Value(), vocabulary));
    }
    RemoveFile(path);

    const alaitake::Result<alaitake::Vocabulary> missingFile =
        alaitake::Vocabulary::Load(
            TempFilePath("vocabulary-does-not-exist.ala"));
    ALAITAKE_EXPECT_FALSE(missingFile.IsOk());
    ALAITAKE_EXPECT_EQ(missingFile.Error().Code(),
                       alaitake::ErrorCode::IoFailure);

    const alaitake::Result<alaitake::Vocabulary> empty =
        alaitake::Vocabulary::Deserialize("");
    ALAITAKE_EXPECT_FALSE(empty.IsOk());
    ALAITAKE_EXPECT_EQ(empty.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    const alaitake::Result<alaitake::Vocabulary> badHeader =
        alaitake::Vocabulary::Deserialize("not a vocabulary\n");
    ALAITAKE_EXPECT_FALSE(badHeader.IsOk());
    ALAITAKE_EXPECT_EQ(badHeader.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    std::string wrongSize = serialized;
    const std::string sizeMarker = "size 7";
    const std::size_t sizePosition = wrongSize.find(sizeMarker);
    ALAITAKE_EXPECT_TRUE(sizePosition != std::string::npos);
    if (sizePosition != std::string::npos) {
        wrongSize.replace(sizePosition, sizeMarker.size(), "size 8");
        const alaitake::Result<alaitake::Vocabulary> sizeMismatch =
            alaitake::Vocabulary::Deserialize(wrongSize);
        ALAITAKE_EXPECT_FALSE(sizeMismatch.IsOk());
        ALAITAKE_EXPECT_EQ(sizeMismatch.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    const std::string trailing = serialized + "trailing\n";
    const alaitake::Result<alaitake::Vocabulary> trailingResult =
        alaitake::Vocabulary::Deserialize(trailing);
    ALAITAKE_EXPECT_FALSE(trailingResult.IsOk());
    ALAITAKE_EXPECT_EQ(trailingResult.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    const std::string truncated = serialized.substr(0, serialized.size() - 2U);
    const alaitake::Result<alaitake::Vocabulary> truncatedResult =
        alaitake::Vocabulary::Deserialize(truncated);
    ALAITAKE_EXPECT_FALSE(truncatedResult.IsOk());
    ALAITAKE_EXPECT_EQ(truncatedResult.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);
}

ALAITAKE_TEST_CASE(ByteLevelTokenizerRoundTripsMultilingualAndPunctuation) {
    const alaitake::Tokenizer tokenizer = MakeBaseTokenizer();
    ALAITAKE_EXPECT_EQ(tokenizer.GetVocabulary().Size(),
                       alaitake::ByteLevelBaseVocabularySize);
    ALAITAKE_EXPECT_TRUE(tokenizer.GetMerges().empty());

    const std::vector<std::string> samples = {
        "",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "你好，世界！",
        "こんにちは、世界。",
        "안녕하세요, 세계!",
        "Привет, мир!",
        "مرحبا بالعالم!",
        "नमस्ते दुनिया!",
        "🙂🚀🔥",
        "!?.,;:'\"()[]{}<>/@#$%^&*_-+=~`|\\",
        "line one\nline two\r\n\ttabbed  spaces",
        std::string("a\0b\xff\xfe", 5U),
    };

    for (const std::string& sample : samples) {
        const alaitake::Result<std::vector<alaitake::TokenId>> encoded =
            tokenizer.Encode(sample);
        ALAITAKE_EXPECT_TRUE(encoded.IsOk());
        if (!encoded) {
            continue;
        }
        ALAITAKE_EXPECT_EQ(encoded.Value().size(), sample.size());
        for (const alaitake::TokenId id : encoded.Value()) {
            ALAITAKE_EXPECT_TRUE(id >= alaitake::SpecialTokenCount);
            ALAITAKE_EXPECT_TRUE(id < tokenizer.GetVocabulary().Size());
        }

        const alaitake::Result<std::string> decoded =
            tokenizer.Decode(encoded.Value());
        ALAITAKE_EXPECT_TRUE(decoded.IsOk());
        if (decoded) {
            ALAITAKE_EXPECT_EQ(decoded.Value(), sample);
        }

        alaitake::DecodeOptions includeSpecials;
        includeSpecials.includeSpecialTokens = true;
        const alaitake::Result<std::string> decodedWithSpecials =
            tokenizer.Decode(encoded.Value(), includeSpecials);
        ALAITAKE_EXPECT_TRUE(decodedWithSpecials.IsOk());
        if (decodedWithSpecials) {
            ALAITAKE_EXPECT_EQ(decodedWithSpecials.Value(), sample);
        }
    }

    const std::vector<alaitake::TokenId> encodedA =
        RequireResult(tokenizer.Encode("A"));
    ALAITAKE_EXPECT_EQ(encodedA.size(), std::size_t{1});
    if (!encodedA.empty()) {
        ALAITAKE_EXPECT_EQ(
            encodedA[0],
            static_cast<alaitake::TokenId>(alaitake::SpecialTokenCount + 65U));
    }
}

ALAITAKE_TEST_CASE(ByteLevelBpeMergesRespectPriorityAndRoundTrip) {
    const alaitake::TokenId byteA = 101;
    const alaitake::TokenId byteB = 102;
    const alaitake::TokenId byteC = 103;

    alaitake::Vocabulary vocabulary = MakeFullVocabulary();
    RequireOk(vocabulary.AddToken("ab"));
    RequireOk(vocabulary.AddToken("bc"));
    const alaitake::TokenId mergedAb = 260;
    const alaitake::TokenId mergedBc = 261;
    std::vector<alaitake::BpeMerge> manualMerges;
    manualMerges.push_back(
        alaitake::BpeMerge{byteB, byteC, mergedBc});
    manualMerges.push_back(
        alaitake::BpeMerge{byteA, byteB, mergedAb});
    const alaitake::Tokenizer manual = RequireResult(
        alaitake::Tokenizer::CreateByteLevelBpe(
            std::move(vocabulary), manualMerges));

    const std::vector<alaitake::TokenId> encodedAbc =
        RequireResult(manual.Encode("abc"));
    ALAITAKE_EXPECT_EQ(encodedAbc.size(), std::size_t{2});
    if (encodedAbc.size() == 2U) {
        ALAITAKE_EXPECT_EQ(encodedAbc[0], byteA);
        ALAITAKE_EXPECT_EQ(encodedAbc[1], mergedBc);
    }
    ALAITAKE_EXPECT_EQ(RequireResult(manual.Decode(encodedAbc)),
                       std::string("abc"));
    ALAITAKE_EXPECT_EQ(RequireResult(manual.Encode("ab")),
                       std::vector<alaitake::TokenId>{mergedAb});

    alaitake::TokenizerTrainingOptions oneMergeOptions;
    oneMergeOptions.vocabularySize = 261;
    oneMergeOptions.minimumPairFrequency = 2;
    const alaitake::Tokenizer trained = RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe("ababababa", oneMergeOptions));
    ALAITAKE_EXPECT_EQ(trained.GetVocabulary().Size(), std::size_t{261});
    ALAITAKE_EXPECT_EQ(trained.GetMerges().size(), std::size_t{1});
    if (trained.GetMerges().size() == 1U) {
        ALAITAKE_EXPECT_EQ(trained.GetMerges()[0].left, byteA);
        ALAITAKE_EXPECT_EQ(trained.GetMerges()[0].right, byteB);
        ALAITAKE_EXPECT_EQ(trained.GetMerges()[0].merged,
                           alaitake::TokenId{260});
    }
    ALAITAKE_EXPECT_EQ(
        RequireResult(trained.Encode("ababab")),
        std::vector<alaitake::TokenId>(3U, alaitake::TokenId{260}));
    ALAITAKE_EXPECT_EQ(
        RequireResult(trained.Encode("aba")),
        (std::vector<alaitake::TokenId>{260, byteA}));
    ALAITAKE_EXPECT_EQ(RequireResult(trained.Encode("ba")),
                       (std::vector<alaitake::TokenId>{byteB, byteA}));
    ALAITAKE_EXPECT_EQ(RequireResult(trained.Decode(
                           RequireResult(trained.Encode("ababababa")))),
                       std::string("ababababa"));

    std::string multilingualCorpus;
    for (int repetition = 0; repetition < 10; ++repetition) {
        multilingualCorpus += "Hello, 世界! مرحبا ";
    }
    alaitake::TokenizerTrainingOptions compressionOptions;
    compressionOptions.vocabularySize = 300;
    compressionOptions.minimumPairFrequency = 2;
    const alaitake::Tokenizer compressed = RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe(
            multilingualCorpus, compressionOptions));
    ALAITAKE_EXPECT_TRUE(compressed.GetMerges().size() > 0U);
    ALAITAKE_EXPECT_TRUE(compressed.GetVocabulary().Size() > 260U);
    ALAITAKE_EXPECT_TRUE(compressed.GetVocabulary().Size() <= 300U);
    const std::vector<alaitake::TokenId> compressedIds =
        RequireResult(compressed.Encode(multilingualCorpus));
    ALAITAKE_EXPECT_TRUE(compressedIds.size() < multilingualCorpus.size());
    ALAITAKE_EXPECT_EQ(RequireResult(compressed.Decode(compressedIds)),
                       multilingualCorpus);
}

ALAITAKE_TEST_CASE(TokenizerHandlesSpecialTokensConsistently) {
    const alaitake::Tokenizer tokenizer = MakeBaseTokenizer();
    const alaitake::Vocabulary& vocabulary = tokenizer.GetVocabulary();
    const alaitake::TokenId pad =
        vocabulary.SpecialTokenId(alaitake::SpecialToken::Pad);
    const alaitake::TokenId bos =
        vocabulary.SpecialTokenId(alaitake::SpecialToken::Bos);
    const alaitake::TokenId eos =
        vocabulary.SpecialTokenId(alaitake::SpecialToken::Eos);
    const alaitake::TokenId unk =
        vocabulary.SpecialTokenId(alaitake::SpecialToken::Unk);
    const alaitake::TokenId byteH = RequireResult(vocabulary.IdForToken("h"));
    const alaitake::TokenId byteI = RequireResult(vocabulary.IdForToken("i"));
    const alaitake::TokenId byteA = RequireResult(vocabulary.IdForToken("a"));
    const alaitake::TokenId byteB = RequireResult(vocabulary.IdForToken("b"));

    const std::string ordinaryText = "<bos>hi<eos>";
    const std::vector<alaitake::TokenId> ordinaryIds =
        RequireResult(tokenizer.Encode(ordinaryText));
    ALAITAKE_EXPECT_EQ(ordinaryIds.size(), ordinaryText.size());
    for (const alaitake::TokenId id : ordinaryIds) {
        ALAITAKE_EXPECT_TRUE(!vocabulary.IsSpecialToken(id));
    }
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(ordinaryIds)),
                       ordinaryText);

    alaitake::EncodeOptions parseSpecials;
    parseSpecials.parseSpecialTokens = true;
    const std::vector<alaitake::TokenId> parsedIds =
        RequireResult(tokenizer.Encode(ordinaryText, parseSpecials));
    ALAITAKE_EXPECT_EQ(parsedIds,
                       (std::vector<alaitake::TokenId>{bos, byteH, byteI, eos}));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(parsedIds)),
                       std::string("hi"));

    alaitake::DecodeOptions includeSpecials;
    includeSpecials.includeSpecialTokens = true;
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(parsedIds, includeSpecials)),
                       ordinaryText);

    alaitake::EncodeOptions addBoundaries;
    addBoundaries.addBeginningOfSequence = true;
    addBoundaries.addEndOfSequence = true;
    const std::vector<alaitake::TokenId> boundaryIds =
        RequireResult(tokenizer.Encode("hi", addBoundaries));
    ALAITAKE_EXPECT_EQ(boundaryIds,
                       (std::vector<alaitake::TokenId>{bos, byteH, byteI, eos}));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(boundaryIds)),
                       std::string("hi"));
    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Decode(boundaryIds, includeSpecials)),
        std::string("<bos>hi<eos>"));

    const std::vector<alaitake::TokenId> emptyBoundaryIds =
        RequireResult(tokenizer.Encode("", addBoundaries));
    ALAITAKE_EXPECT_EQ(emptyBoundaryIds,
                       (std::vector<alaitake::TokenId>{bos, eos}));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(emptyBoundaryIds)),
                       std::string(""));
    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Decode(emptyBoundaryIds, includeSpecials)),
        std::string("<bos><eos>"));

    const std::vector<alaitake::TokenId> consecutiveIds =
        RequireResult(tokenizer.Encode("<pad><unk><bos><eos>", parseSpecials));
    ALAITAKE_EXPECT_EQ(consecutiveIds,
                       (std::vector<alaitake::TokenId>{pad, unk, bos, eos}));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(consecutiveIds)),
                       std::string(""));
    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Decode(consecutiveIds, includeSpecials)),
        std::string("<pad><unk><bos><eos>"));

    const std::string mixed = "a<unk>b<unk>";
    const std::vector<alaitake::TokenId> mixedIds =
        RequireResult(tokenizer.Encode(mixed, parseSpecials));
    ALAITAKE_EXPECT_EQ(mixedIds,
                       (std::vector<alaitake::TokenId>{byteA, unk, byteB, unk}));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(mixedIds)),
                       std::string("ab"));
    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Decode(mixedIds, includeSpecials)), mixed);

    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Encode("<bo", parseSpecials)),
        RequireResult(tokenizer.Encode("<bo")));
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(
                           RequireResult(tokenizer.Encode("<bo", parseSpecials)))),
                       std::string("<bo"));

    const std::vector<alaitake::TokenId> explicitIds = {bos, byteH, unk, byteI,
                                                        eos};
    ALAITAKE_EXPECT_EQ(RequireResult(tokenizer.Decode(explicitIds)),
                       std::string("hi"));
    ALAITAKE_EXPECT_EQ(
        RequireResult(tokenizer.Decode(explicitIds, includeSpecials)),
        std::string("<bos>h<unk>i<eos>"));
}

ALAITAKE_TEST_CASE(TokenizerDetectsUnknownBytesAndRejectsInvalidOperations) {
    alaitake::Vocabulary partial =
        RequireResult(alaitake::Vocabulary::Create());
    RequireOk(partial.AddToken("a"));
    RequireOk(partial.AddToken("b"));
    const alaitake::Tokenizer partialTokenizer = RequireResult(
        alaitake::Tokenizer::CreateByteLevelBpe(std::move(partial)));
    const alaitake::TokenId unk =
        partialTokenizer.GetVocabulary().SpecialTokenId(alaitake::SpecialToken::Unk);

    const std::vector<alaitake::TokenId> partialIds =
        RequireResult(partialTokenizer.Encode("abc"));
    ALAITAKE_EXPECT_EQ(partialIds,
                       (std::vector<alaitake::TokenId>{4, 5, unk}));
    ALAITAKE_EXPECT_EQ(RequireResult(partialTokenizer.Decode(partialIds)),
                       std::string("ab"));

    alaitake::DecodeOptions includeSpecials;
    includeSpecials.includeSpecialTokens = true;
    ALAITAKE_EXPECT_EQ(
        RequireResult(partialTokenizer.Decode(partialIds, includeSpecials)),
        std::string("ab<unk>"));

    const std::vector<alaitake::TokenId> onlyUnknown =
        RequireResult(partialTokenizer.Encode("!"));
    ALAITAKE_EXPECT_EQ(onlyUnknown,
                       std::vector<alaitake::TokenId>{unk});
    ALAITAKE_EXPECT_EQ(RequireResult(partialTokenizer.Decode(onlyUnknown)),
                       std::string(""));
    ALAITAKE_EXPECT_EQ(
        RequireResult(partialTokenizer.Decode(onlyUnknown, includeSpecials)),
        std::string("<unk>"));

    const alaitake::Result<std::string> invalidDecode =
        partialTokenizer.Decode({4, 999});
    ALAITAKE_EXPECT_FALSE(invalidDecode.IsOk());
    ALAITAKE_EXPECT_EQ(invalidDecode.Error().Code(),
                       alaitake::ErrorCode::NotFound);

    const alaitake::TokenId byteA = 101;
    const alaitake::TokenId byteB = 102;
    const alaitake::TokenId byteC = 103;
    const alaitake::TokenId bos = 1;

    {
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{byteA, byteB, 9999}};
        const alaitake::Result<alaitake::Tokenizer> invalid =
            alaitake::Tokenizer::CreateByteLevelBpe(
                MakeFullVocabulary(), merges);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Vocabulary vocabulary = MakeFullVocabulary();
        RequireOk(vocabulary.AddToken("ab"));
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{bos, byteA, 260}};
        const alaitake::Result<alaitake::Tokenizer> invalid =
            alaitake::Tokenizer::CreateByteLevelBpe(
                std::move(vocabulary), merges);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Vocabulary vocabulary = MakeFullVocabulary();
        RequireOk(vocabulary.AddToken("ba"));
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{byteA, byteB, 260}};
        const alaitake::Result<alaitake::Tokenizer> invalid =
            alaitake::Tokenizer::CreateByteLevelBpe(
                std::move(vocabulary), merges);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Vocabulary vocabulary = MakeFullVocabulary();
        RequireOk(vocabulary.AddToken("ab"));
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{byteA, byteB, 260},
            alaitake::BpeMerge{byteA, byteB, 260}};
        const alaitake::Result<alaitake::Tokenizer> invalid =
            alaitake::Tokenizer::CreateByteLevelBpe(
                std::move(vocabulary), merges);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Vocabulary vocabulary = MakeFullVocabulary();
        RequireOk(vocabulary.AddToken("ab"));
        RequireOk(vocabulary.AddToken("abc"));
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{260, byteC, 261}};
        const alaitake::Result<alaitake::Tokenizer> invalid =
            alaitake::Tokenizer::CreateByteLevelBpe(
                std::move(vocabulary), merges);
        ALAITAKE_EXPECT_FALSE(invalid.IsOk());
        ALAITAKE_EXPECT_EQ(invalid.Error().Code(),
                           alaitake::ErrorCode::InvalidArgument);
    }

    {
        alaitake::Vocabulary vocabulary = MakeFullVocabulary();
        RequireOk(vocabulary.AddToken("ab"));
        RequireOk(vocabulary.AddToken("abc"));
        const std::vector<alaitake::BpeMerge> merges = {
            alaitake::BpeMerge{byteA, byteB, 260},
            alaitake::BpeMerge{260, byteC, 261}};
        const alaitake::Tokenizer valid = RequireResult(
            alaitake::Tokenizer::CreateByteLevelBpe(
                std::move(vocabulary), merges));
        ALAITAKE_EXPECT_EQ(RequireResult(valid.Encode("abc")),
                           std::vector<alaitake::TokenId>{261});
        ALAITAKE_EXPECT_EQ(
            RequireResult(valid.Decode(
                RequireResult(valid.Encode("abcabc")))),
            std::string("abcabc"));
    }

    const alaitake::Result<alaitake::Tokenizer> emptyCorpus =
        alaitake::Tokenizer::TrainByteLevelBpe("", BaseOptions());
    ALAITAKE_EXPECT_FALSE(emptyCorpus.IsOk());
    ALAITAKE_EXPECT_EQ(emptyCorpus.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    alaitake::TokenizerTrainingOptions tooSmall = BaseOptions();
    tooSmall.vocabularySize = 259;
    const alaitake::Result<alaitake::Tokenizer> tooSmallResult =
        alaitake::Tokenizer::TrainByteLevelBpe("abc", tooSmall);
    ALAITAKE_EXPECT_FALSE(tooSmallResult.IsOk());
    ALAITAKE_EXPECT_EQ(tooSmallResult.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    alaitake::TokenizerTrainingOptions lowFrequency = BaseOptions();
    lowFrequency.minimumPairFrequency = 1;
    const alaitake::Result<alaitake::Tokenizer> lowFrequencyResult =
        alaitake::Tokenizer::TrainByteLevelBpe("abc", lowFrequency);
    ALAITAKE_EXPECT_FALSE(lowFrequencyResult.IsOk());
    ALAITAKE_EXPECT_EQ(lowFrequencyResult.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    alaitake::TokenizerTrainingOptions hugeVocabulary = BaseOptions();
    hugeVocabulary.vocabularySize = std::numeric_limits<std::size_t>::max();
    const alaitake::Result<alaitake::Tokenizer> hugeResult =
        alaitake::Tokenizer::TrainByteLevelBpe("abc", hugeVocabulary);
    ALAITAKE_EXPECT_FALSE(hugeResult.IsOk());
    ALAITAKE_EXPECT_EQ(hugeResult.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);

    alaitake::TokenizerTrainingOptions generous = BaseOptions();
    generous.vocabularySize = 1000;
    const alaitake::Tokenizer noPairs = RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe("ab", generous));
    ALAITAKE_EXPECT_TRUE(noPairs.GetMerges().empty());
    ALAITAKE_EXPECT_EQ(noPairs.GetVocabulary().Size(), std::size_t{260});
    const alaitake::Tokenizer onePair = RequireResult(
        alaitake::Tokenizer::TrainByteLevelBpe("abab", generous));
    ALAITAKE_EXPECT_EQ(onePair.GetMerges().size(), std::size_t{1});
    ALAITAKE_EXPECT_EQ(onePair.GetVocabulary().Size(), std::size_t{261});
    ALAITAKE_EXPECT_EQ(RequireResult(onePair.Decode(
                           RequireResult(onePair.Encode("abab")))),
                       std::string("abab"));
}

ALAITAKE_TEST_CASE(TokenizerTrainsDeterministicallyAndSerializes) {
    std::string corpus;
    for (int repetition = 0; repetition < 50; ++repetition) {
        corpus += "Hello, Alaitake! 你好，世界！ مرحبا 12345 ***\n";
    }

    alaitake::TokenizerTrainingOptions options;
    options.vocabularySize = 320;
    options.minimumPairFrequency = 2;
    const alaitake::Tokenizer first =
        RequireResult(alaitake::Tokenizer::TrainByteLevelBpe(corpus, options));
    const alaitake::Tokenizer second =
        RequireResult(alaitake::Tokenizer::TrainByteLevelBpe(corpus, options));

    ALAITAKE_EXPECT_TRUE(first.GetMerges().size() > 0U);
    ALAITAKE_EXPECT_TRUE(first.GetVocabulary().Size() > 260U);
    ALAITAKE_EXPECT_TRUE(first.GetVocabulary().Size() <= 320U);
    ALAITAKE_EXPECT_TRUE(SameVocabulary(first.GetVocabulary(),
                                        second.GetVocabulary()));
    ALAITAKE_EXPECT_TRUE(SameMerges(first.GetMerges(), second.GetMerges()));

    const std::vector<alaitake::TokenId> firstIds =
        RequireResult(first.Encode(corpus));
    const std::vector<alaitake::TokenId> secondIds =
        RequireResult(second.Encode(corpus));
    ALAITAKE_EXPECT_EQ(firstIds, secondIds);
    ALAITAKE_EXPECT_TRUE(firstIds.size() < corpus.size());
    ALAITAKE_EXPECT_EQ(RequireResult(first.Decode(firstIds)), corpus);

    const std::string path = TempFilePath("tokenizer-roundtrip.ala");
    RemoveFile(path);
    const alaitake::Status saveStatus = first.Save(path);
    ALAITAKE_EXPECT_TRUE(saveStatus.IsOk());

    alaitake::Result<alaitake::Tokenizer> loaded =
        alaitake::Tokenizer::Load(path);
    ALAITAKE_EXPECT_TRUE(loaded.IsOk());
    if (loaded) {
        ALAITAKE_EXPECT_TRUE(
            SameVocabulary(loaded.Value().GetVocabulary(),
                           first.GetVocabulary()));
        ALAITAKE_EXPECT_TRUE(
            SameMerges(loaded.Value().GetMerges(), first.GetMerges()));
        const std::string sample = "Hello 世界!";
        ALAITAKE_EXPECT_EQ(RequireResult(loaded.Value().Encode(sample)),
                           RequireResult(first.Encode(sample)));
        ALAITAKE_EXPECT_EQ(RequireResult(loaded.Value().Decode(
                               RequireResult(loaded.Value().Encode(corpus)))),
                           corpus);
    }
    RemoveFile(path);

    const alaitake::Result<alaitake::Tokenizer> missing =
        alaitake::Tokenizer::Load(
            TempFilePath("tokenizer-does-not-exist.ala"));
    ALAITAKE_EXPECT_FALSE(missing.IsOk());
    ALAITAKE_EXPECT_EQ(missing.Error().Code(),
                       alaitake::ErrorCode::IoFailure);

    const std::string malformedPath = TempFilePath("tokenizer-malformed.ala");
    RemoveFile(malformedPath);
    WriteTestFile(malformedPath, "not a tokenizer\n");
    const alaitake::Result<alaitake::Tokenizer> malformed =
        alaitake::Tokenizer::Load(malformedPath);
    ALAITAKE_EXPECT_FALSE(malformed.IsOk());
    ALAITAKE_EXPECT_EQ(malformed.Error().Code(),
                       alaitake::ErrorCode::InvalidArgument);
    RemoveFile(malformedPath);
}

}  // namespace
