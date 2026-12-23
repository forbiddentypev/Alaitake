#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace alaitake {

// Symmetric signed-int8 quantization of a floating rank-2 tensor, with one
// scale per row. QuantizedMatrix is an offline analysis representation; the
// active Runtime continues to execute the original floating model.
struct QuantizedMatrix {
    std::vector<std::int8_t> values;
    std::vector<double> scales;
    std::size_t rows = 0U;
    std::size_t columns = 0U;
    DataType originalType = DataType::Float32;

    // Bytes for quantized values and scales, excluding container metadata.
    std::size_t StorageBytes() const noexcept;
};

struct QuantizationErrorStats {
    std::size_t elements = 0U;
    double maximumAbsoluteError = 0.0;
    double meanAbsoluteError = 0.0;
    double relativeFrobeniusError = 0.0;
};

// Quantizes each row as q = round(value / scale), clamped to [-127, 127],
// where scale = max(abs(row)) / 127. All-zero rows use scale zero and q zero.
Result<QuantizedMatrix> QuantizeMatrixInt8PerRow(const Tensor& tensor);

// Reconstructs a floating Tensor with the original shape and data type.
Result<Tensor> DequantizeMatrixInt8(const QuantizedMatrix& quantized);

// Measures reconstruction error between an original and reconstructed tensor.
Result<QuantizationErrorStats> EvaluateQuantizationError(
    const Tensor& original,
    const Tensor& reconstructed);

}  // namespace alaitake
