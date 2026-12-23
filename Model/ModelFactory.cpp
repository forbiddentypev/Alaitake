#include "Model/ModelFactory.h"

#include "Model/Embeddings/PositionalEmbeddings.h"
#include "Model/Embeddings/TokenEmbeddings.h"
#include "Model/Output/OutputProjection.h"
#include "Model/Parameters/Initialization/ParameterInitializer.h"
#include "Model/Transformer/Normalization/LayerNormalization.h"
#include "Model/Transformer/TransformerStack/TransformerStack.h"

#include <cstdint>
#include <utility>

namespace alaitake {

Result<AlaitakeModel> ModelFactory::Create(const ModelConfig& config,
                                           std::uint64_t seed) {
    const Status configStatus = config.Validate();
    if (!configStatus) {
        return Result<AlaitakeModel>::Failure(configStatus);
    }

    ParameterInitializer initializer(seed);
    Result<TokenEmbeddings> tokenEmbeddings = TokenEmbeddings::Create(
        config.vocabularySize, config.embeddingDimension, config.dataType,
        config.initializationStandardDeviation, initializer);
    if (!tokenEmbeddings) {
        return Result<AlaitakeModel>::Failure(tokenEmbeddings.Error());
    }
    Result<PositionalEmbeddings> positionalEmbeddings =
        PositionalEmbeddings::Create(
            config.contextLength, config.embeddingDimension,
            config.dataType, config.initializationStandardDeviation,
            initializer);
    if (!positionalEmbeddings) {
        return Result<AlaitakeModel>::Failure(
            positionalEmbeddings.Error());
    }
    Result<TransformerStack> transformerStack =
        TransformerStack::Create(config, initializer);
    if (!transformerStack) {
        return Result<AlaitakeModel>::Failure(
            transformerStack.Error());
    }
    Result<LayerNormalization> finalNormalization =
        LayerNormalization::Create(
            config.embeddingDimension, config.layerNormEpsilon,
            config.dataType, initializer);
    if (!finalNormalization) {
        return Result<AlaitakeModel>::Failure(
            finalNormalization.Error());
    }
    Result<OutputProjection> outputProjection =
        OutputProjection::Create(
            config.vocabularySize, config.embeddingDimension,
            config.dataType, config.initializationStandardDeviation,
            initializer);
    if (!outputProjection) {
        return Result<AlaitakeModel>::Failure(
            outputProjection.Error());
    }

    return Result<AlaitakeModel>::Success(AlaitakeModel(
        config, std::move(tokenEmbeddings).Value(),
        std::move(positionalEmbeddings).Value(),
        std::move(transformerStack).Value(),
        std::move(finalNormalization).Value(),
        std::move(outputProjection).Value()));
}

}  // namespace alaitake
