#pragma once

#include "Core/Result.h"
#include "Core/Status.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace alaitake {

// Provenance and licensing metadata that must be recorded for every corpus.
struct DatasetProvenance {
    std::string name;
    std::string source;
    std::string license;
    std::string version;
    std::string notes;

    Status Validate() const;
};

// Configurable quality requirements enforced when a text dataset is created.
struct DatasetQualityPolicy {
    std::size_t minimumDocumentCount = 1;
    std::size_t minimumDocumentCharacters = 1;
    std::size_t minimumTotalCharacters = 1;
    double maximumDuplicateFraction = 0.5;

    Status Validate() const;
};

struct TextPreprocessingOptions {
    bool normalizeLineEndings = true;
    bool stripByteOrderMark = true;
    bool trimWhitespace = true;
};

// Normalizes line endings, optionally removes a leading UTF-8 BOM, and
// optionally trims leading and trailing ASCII whitespace.
std::string PreprocessText(
    std::string_view text,
    const TextPreprocessingOptions& options = {});

// Validated collection of text documents with explicit provenance and license
// metadata. Documents are separated by blank lines when loaded from a file.
class TextDataset {
public:
    static Result<TextDataset> Create(
        std::vector<std::string> documents,
        DatasetProvenance provenance,
        const DatasetQualityPolicy& policy = {},
        const TextPreprocessingOptions& preprocessing = {});

    static Result<TextDataset> Load(
        const std::string& path,
        DatasetProvenance provenance,
        const DatasetQualityPolicy& policy = {},
        const TextPreprocessingOptions& preprocessing = {});

    const std::vector<std::string>& Documents() const noexcept;
    const DatasetProvenance& Provenance() const noexcept;
    std::size_t DocumentCount() const noexcept;
    std::size_t TotalCharacters() const noexcept;

private:
    TextDataset(std::vector<std::string> documents,
                DatasetProvenance provenance);

    std::vector<std::string> mDocuments;
    DatasetProvenance mProvenance;
    std::size_t mTotalCharacters = 0;
};

}  // namespace alaitake
