#include "Training/DataPipeline/TextDataset.h"

#include "Core/Status.h"

#include <cstddef>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace alaitake {
namespace {

bool IsAsciiWhitespace(char character) noexcept {
    return character == ' ' || character == '\t' || character == '\n' ||
           character == '\r' || character == '\f' || character == '\v';
}

std::string TrimWhitespace(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && IsAsciiWhitespace(text[begin])) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && IsAsciiWhitespace(text[end - 1U])) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}

std::string ToLowerAscii(std::string_view text) {
    std::string result;
    result.reserve(text.size());
    for (const char character : text) {
        if (character >= 'A' && character <= 'Z') {
            result.push_back(
                static_cast<char>(character - 'A' + 'a'));
        } else {
            result.push_back(character);
        }
    }
    return result;
}

Status ValidateExplicitMetadataField(std::string_view fieldValue,
                                     std::string_view fieldName) {
    const std::string trimmed = TrimWhitespace(fieldValue);
    if (trimmed.empty()) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset provenance " + std::string(fieldName) +
                " must not be empty");
    }
    const std::string lowered = ToLowerAscii(trimmed);
    if (lowered == "unknown" || lowered == "unspecified" ||
        lowered == "tbd") {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset provenance " + std::string(fieldName) +
                " must explicitly identify its value");
    }
    return Status::Ok();
}

DatasetProvenance NormalizeProvenance(DatasetProvenance provenance) {
    provenance.name = TrimWhitespace(provenance.name);
    provenance.source = TrimWhitespace(provenance.source);
    provenance.license = TrimWhitespace(provenance.license);
    provenance.version = TrimWhitespace(provenance.version);
    provenance.notes = TrimWhitespace(provenance.notes);
    return provenance;
}

std::vector<std::string> SplitDocuments(std::string_view text) {
    std::vector<std::string> documents;
    std::string current;
    std::size_t position = 0;
    while (position <= text.size()) {
        const std::size_t newline = text.find('\n', position);
        const std::size_t lineEnd =
            newline == std::string_view::npos ? text.size() : newline;
        const std::string_view line =
            text.substr(position, lineEnd - position);
        bool blank = true;
        for (const char character : line) {
            if (!IsAsciiWhitespace(character)) {
                blank = false;
                break;
            }
        }
        if (blank) {
            if (!current.empty()) {
                documents.push_back(std::move(current));
                current.clear();
            }
        } else {
            if (!current.empty()) {
                current.push_back('\n');
            }
            current.append(line.data(), line.size());
        }
        if (newline == std::string_view::npos) {
            break;
        }
        position = newline + 1U;
    }
    if (!current.empty()) {
        documents.push_back(std::move(current));
    }
    return documents;
}

Result<std::vector<std::string>> ValidateDocuments(
    std::vector<std::string> documents,
    const DatasetQualityPolicy& policy) {
    const Status policyStatus = policy.Validate();
    if (!policyStatus) {
        return Result<std::vector<std::string>>::Failure(policyStatus);
    }
    if (documents.size() < policy.minimumDocumentCount) {
        return Result<std::vector<std::string>>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset contains fewer documents than the quality policy requires"));
    }

    std::size_t totalCharacters = 0;
    std::size_t duplicateCount = 0;
    std::unordered_set<std::string_view> seenDocuments;
    seenDocuments.reserve(documents.size());
    for (const std::string& document : documents) {
        if (document.size() < policy.minimumDocumentCharacters) {
            return Result<std::vector<std::string>>::Failure(Status::Failure(
                ErrorCode::InvalidArgument,
                "Dataset document is shorter than the quality policy requires"));
        }
        totalCharacters += document.size();
        if (!seenDocuments.insert(document).second) {
            ++duplicateCount;
        }
    }
    if (totalCharacters < policy.minimumTotalCharacters) {
        return Result<std::vector<std::string>>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset total character count is below the quality policy minimum"));
    }
    const double duplicateFraction =
        static_cast<double>(duplicateCount) /
        static_cast<double>(documents.size());
    if (duplicateFraction > policy.maximumDuplicateFraction) {
        return Result<std::vector<std::string>>::Failure(Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset duplicate document fraction exceeds the quality policy limit"));
    }
    return Result<std::vector<std::string>>::Success(std::move(documents));
}

}  // namespace

Status DatasetProvenance::Validate() const {
    const Status nameStatus =
        ValidateExplicitMetadataField(name, "name");
    if (!nameStatus) {
        return nameStatus;
    }
    const Status sourceStatus =
        ValidateExplicitMetadataField(source, "source");
    if (!sourceStatus) {
        return sourceStatus;
    }
    const Status licenseStatus =
        ValidateExplicitMetadataField(license, "license");
    if (!licenseStatus) {
        return licenseStatus;
    }
    return ValidateExplicitMetadataField(version, "version");
}

Status DatasetQualityPolicy::Validate() const {
    if (minimumDocumentCount == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset minimumDocumentCount must be greater than zero");
    }
    if (minimumDocumentCharacters == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset minimumDocumentCharacters must be greater than zero");
    }
    if (minimumTotalCharacters == 0U) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset minimumTotalCharacters must be greater than zero");
    }
    if (!(maximumDuplicateFraction >= 0.0 &&
          maximumDuplicateFraction <= 1.0)) {
        return Status::Failure(
            ErrorCode::InvalidArgument,
            "Dataset maximumDuplicateFraction must be between zero and one");
    }
    return Status::Ok();
}

std::string PreprocessText(std::string_view text,
                           const TextPreprocessingOptions& options) {
    std::string_view source = text;
    if (options.stripByteOrderMark && source.size() >= 3U &&
        static_cast<unsigned char>(source[0]) == 0xEFU &&
        static_cast<unsigned char>(source[1]) == 0xBBU &&
        static_cast<unsigned char>(source[2]) == 0xBFU) {
        source.remove_prefix(3U);
    }

    std::string normalized;
    normalized.reserve(source.size());
    if (!options.normalizeLineEndings) {
        normalized.assign(source.data(), source.size());
    } else {
        for (std::size_t index = 0; index < source.size(); ++index) {
            const char character = source[index];
            if (character == '\r') {
                if (index + 1U < source.size() && source[index + 1U] == '\n') {
                    ++index;
                }
                normalized.push_back('\n');
            } else {
                normalized.push_back(character);
            }
        }
    }
    if (options.trimWhitespace) {
        return TrimWhitespace(normalized);
    }
    return normalized;
}

Result<TextDataset> TextDataset::Create(
    std::vector<std::string> documents,
    DatasetProvenance provenance,
    const DatasetQualityPolicy& policy,
    const TextPreprocessingOptions& preprocessing) {
    DatasetProvenance normalizedProvenance =
        NormalizeProvenance(std::move(provenance));
    const Status provenanceStatus = normalizedProvenance.Validate();
    if (!provenanceStatus) {
        return Result<TextDataset>::Failure(provenanceStatus);
    }

    std::vector<std::string> processed;
    processed.reserve(documents.size());
    for (std::string& document : documents) {
        processed.push_back(PreprocessText(document, preprocessing));
    }
    Result<std::vector<std::string>> validated =
        ValidateDocuments(std::move(processed), policy);
    if (!validated) {
        return Result<TextDataset>::Failure(validated.Error());
    }
    return Result<TextDataset>::Success(TextDataset(
        std::move(validated).Value(), std::move(normalizedProvenance)));
}

Result<TextDataset> TextDataset::Load(
    const std::string& path,
    DatasetProvenance provenance,
    const DatasetQualityPolicy& policy,
    const TextPreprocessingOptions& preprocessing) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return Result<TextDataset>::Failure(Status::Failure(
            ErrorCode::IoFailure, "Unable to open dataset file: " + path));
    }
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    if (file.bad()) {
        return Result<TextDataset>::Failure(Status::Failure(
            ErrorCode::IoFailure, "Unable to read dataset file: " + path));
    }

    std::string normalized = PreprocessText(content, preprocessing);
    std::vector<std::string> documents = SplitDocuments(normalized);
    if (preprocessing.trimWhitespace) {
        for (std::string& document : documents) {
            document = TrimWhitespace(document);
        }
    }
    return Create(std::move(documents), std::move(provenance), policy,
                  preprocessing);
}

TextDataset::TextDataset(std::vector<std::string> documents,
                         DatasetProvenance provenance)
    : mDocuments(std::move(documents)),
      mProvenance(std::move(provenance)) {
    for (const std::string& document : mDocuments) {
        mTotalCharacters += document.size();
    }
}

const std::vector<std::string>& TextDataset::Documents() const noexcept {
    return mDocuments;
}

const DatasetProvenance& TextDataset::Provenance() const noexcept {
    return mProvenance;
}

std::size_t TextDataset::DocumentCount() const noexcept {
    return mDocuments.size();
}

std::size_t TextDataset::TotalCharacters() const noexcept {
    return mTotalCharacters;
}

}  // namespace alaitake
