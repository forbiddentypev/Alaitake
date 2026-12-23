#pragma once

#include "Core/Numerical/DataType.h"
#include "Core/Numerical/Tensor.h"
#include "Core/Result.h"
#include "Model/Embeddings/PositionalEmbeddings.h"
#include "Model/Embeddings/TokenEmbeddings.h"
#include "Model/ModelConfig.h"
#include "Model/Output/Logits.h"
#include "Model/Output/OutputProjection.h"
#include "Model/Transformer/Normalization/LayerNormalization.h"
#include "Model/Transformer/TransformerStack/TransformerStack.h"

#include <cstddef>
#include <vector>

namespace alaitake {

class ModelFactory;

// Complete decoder-only Transformer model. Forward maps integer token IDs of
// shape {batch, sequence} to logits of shape
// {batch, sequence, vocabularySize} without computing probabilities.
class AlaitakeModel {
public:
    AlaitakeModel(const AlaitakeModel&) = delete;
    AlaitakeModel& operator=(const AlaitakeModel&) = delete;
    AlaitakeModel(AlaitakeModel&&) noexcept = default;
    AlaitakeModel& operator=(AlaitakeModel&&) noexcept = default;
    ~AlaitakeModel() = default;

    Result<Logits> Forward(const Tensor& tokenIds) const;

    const ModelConfig& Configuration() const noexcept;
    DataType Type() const noexcept;
    std::size_t ParameterCount() const noexcept;
    std::vector<const Tensor*> ParameterTensors() const;
    std::vector<Tensor*> MutableParameterTensors();

private:
    friend class ModelFactory;

    AlaitakeModel(ModelConfig config,
                  TokenEmbeddings tokenEmbeddings,
                  PositionalEmbeddings positionalEmbeddings,
                  TransformerStack transformerStack,
                  LayerNormalization finalNormalization,
                  OutputProjection outputProjection);

    ModelConfig mConfig;
    TokenEmbeddings mTokenEmbeddings;
    PositionalEmbeddings mPositionalEmbeddings;
    TransformerStack mTransformerStack;
    LayerNormalization mFinalNormalization;
    OutputProjection mOutputProjection;
};

}  // namespace alaitake
