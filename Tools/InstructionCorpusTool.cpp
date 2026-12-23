#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Translation {
    std::string_view english, spanish, french;
};

constexpr std::array<Translation, 40> Words{{
    {"apple", "manzana", "pomme"}, {"bread", "pan", "pain"},
    {"water", "agua", "eau"}, {"book", "libro", "livre"},
    {"house", "casa", "maison"}, {"red", "rojo", "rouge"},
    {"green", "verde", "vert"}, {"blue", "azul", "bleu"},
    {"yellow", "amarillo", "jaune"}, {"black", "negro", "noir"},
    {"white", "blanco", "blanc"}, {"garden", "jardín", "jardin"},
    {"tree", "árbol", "arbre"}, {"river", "río", "rivière"},
    {"sun", "sol", "soleil"}, {"moon", "luna", "lune"},
    {"table", "mesa", "table"}, {"chair", "silla", "chaise"},
    {"door", "puerta", "porte"}, {"window", "ventana", "fenêtre"},
    {"paper", "papel", "papier"}, {"stone", "piedra", "pierre"},
    {"mountain", "montaña", "montagne"}, {"cloud", "nube", "nuage"},
    {"rain", "lluvia", "pluie"}, {"snow", "nieve", "neige"},
    {"road", "camino", "route"}, {"bridge", "puente", "pont"},
    {"city", "ciudad", "ville"}, {"village", "pueblo", "village"},
    {"morning", "mañana", "matin"}, {"night", "noche", "nuit"},
    {"friend", "amigo", "ami"}, {"music", "música", "musique"},
    {"flower", "flor", "fleur"}, {"leaf", "hoja", "feuille"},
    {"field", "campo", "champ"}, {"sea", "mar", "mer"},
    {"light", "luz", "lumière"}, {"wind", "viento", "vent"}
}};

bool Read(const char* path, std::vector<std::string>& lines,
          std::set<std::string>& prompts, bool keepLines) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos) return false;
        const auto prompt = line.substr(first + 1, second - first - 1);
        if (keepLines && !prompts.insert(prompt).second) return false;
        if (!keepLines && !prompts.insert(prompt).second) return false;
        if (keepLines) lines.push_back(line);
    }
    return !file.bad();
}

std::string Upper(std::string word) {
    for (char& c : word) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    return word;
}

int PretrainingText(const char* instructions, const char* baseText, const char* destination) {
    for (const char* input : {instructions, baseText}) {
        std::error_code error;
        if (std::filesystem::equivalent(input, destination, error)) {
            std::cerr << "Output must differ from input files\n";
            return 1;
        }
    }
    std::ifstream rows(instructions, std::ios::binary);
    std::ifstream base(baseText, std::ios::binary);
    if (!rows || !base) { std::cerr << "Cannot open input\n"; return 1; }
    std::ofstream output(destination, std::ios::binary | std::ios::trunc);
    if (!output) { std::cerr << "Cannot open output\n"; return 1; }
    std::string line;
    while (std::getline(base, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) output << line << '\n';
    }
    while (std::getline(rows, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto first = line.find('\t');
        const auto second = first == std::string::npos ? first : line.find('\t', first + 1);
        if (first == std::string::npos || second == std::string::npos) {
            std::cerr << "Invalid instruction row\n";
            return 1;
        }
        const auto third = line.find('\t', second + 1);
        if (third != std::string::npos) {
            auto history = line.substr(third + 1);
            std::size_t offset = 0;
            while ((offset = history.find("\\n", offset)) != std::string::npos) {
                history.replace(offset, 2, "\n");
                ++offset;
            }
            if (!history.empty()) output << history << '\n';
        }
        output << "User: " << line.substr(first + 1, second - first - 1)
               << "\nAssistant: " << line.substr(second + 1, third == std::string::npos
                    ? third : third - second - 1) << '\n';
    }
    output.close();
    if (rows.bad() || base.bad() || !output) { std::cerr << "I/O failure\n"; return 1; }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string_view(argv[1]) == "--pretrain")
        return PretrainingText(argv[2], argv[3], argv[4]);
    if (argc != 5) {
        std::cerr << "Usage: InstructionCorpusTool BASE_TSV VALIDATION_TSV BENCHMARK_TSV OUTPUT_TSV\n"
                     "       InstructionCorpusTool --pretrain TRAIN_TSV BASE_TEXT OUTPUT_TEXT\n";
        return 2;
    }
    for (int i = 1; i <= 3; ++i) {
        std::error_code error;
        if (std::filesystem::equivalent(argv[i], argv[4], error)) {
            std::cerr << "Output must differ from input files\n";
            return 1;
        }
    }
    std::vector<std::string> base;
    std::set<std::string> used;
    if (!Read(argv[1], base, used, true) || !Read(argv[2], base, used, false) ||
        !Read(argv[3], base, used, false)) {
        std::cerr << "Cannot read TSV files or prompts overlap between splits\n";
        return 1;
    }
    std::ofstream output(argv[4], std::ios::binary | std::ios::trunc);
    if (!output) { std::cerr << "Cannot open output\n"; return 1; }
    output << "# category\tuser prompt\tassistant response\n";
    for (const auto& line : base) output << line << '\n';
    std::size_t added = 0;
    auto emit = [&](std::string_view category, std::string prompt, std::string answer) {
        // Only prompts are used for decontamination. Held-out answers are never
        // copied into the training output.
        if (used.insert(prompt).second) {
            output << category << '\t' << prompt << '\t' << answer << '\n';
            ++added;
        }
    };
    for (const auto& word : Words) {
        const std::string en(word.english), es(word.spanish), fr(word.french);
        emit("copy", "Repeat exactly: " + en, en);
        emit("case", "Uppercase: " + en, Upper(en));
        emit("case", "Lowercase: " + Upper(en), en);
        emit("instruction", "Give the first letter of " + en + ".", en.substr(0, 1));
        emit("instruction", "Give the last letter of " + en + ".", en.substr(en.size() - 1));
        emit("translation", "Translate " + en + " to Spanish.", es);
        emit("translation", "Translate " + en + " to French.", fr);
        emit("translation", "Traduce " + es + " al inglés.", en);
        emit("translation", "Traduisez " + fr + " en anglais.", en);
    }
    for (int a = 0; a <= 10; ++a) {
        for (int b = 0; b <= 10; ++b) {
            const auto x = std::to_string(a), y = std::to_string(b);
            emit("math", "What is " + x + " + " + y + "?", std::to_string(a + b));
            if (a >= b) emit("math", "What is " + x + " - " + y + "?", std::to_string(a - b));
            if (a <= 5 && b <= 5)
                emit("math", "What is " + x + " * " + y + "?", std::to_string(a * b));
            if (a != b) {
                emit("reasoning", "Which is bigger, " + x + " or " + y + "?", std::to_string(std::max(a, b)));
                emit("reasoning", "Which is smaller, " + x + " or " + y + "?", std::to_string(std::min(a, b)));
            }
        }
        emit("reasoning", "Is " + std::to_string(a) + " an odd number?", a % 2 == 0 ? "no" : "yes");
    }
    output.close();
    if (!output) { std::cerr << "Cannot write output\n"; return 1; }
    std::cout << "base_examples=" << base.size() << " added_examples=" << added << '\n';
    return 0;
}
