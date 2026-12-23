add_library(AlaitakeModel STATIC
  AlaitakeModel.cpp
  AlaitakeModel.h
  ModelConfig.cpp
  ModelConfig.h
  ModelFactory.cpp
  ModelFactory.h
  Embeddings/PositionalEmbeddings.cpp
  Embeddings/PositionalEmbeddings.h
  Embeddings/TokenEmbeddings.cpp
  Embeddings/TokenEmbeddings.h
  Inference/KeyValueCache.cpp
  Inference/KeyValueCache.h
  Output/Logits.cpp
  Output/Logits.h
  Output/OutputProjection.cpp
  Output/OutputProjection.h
  Output/Probability.cpp
  Output/Probability.h
  Parameters/Biases/Bias.cpp
  Parameters/Biases/Bias.h
  Parameters/Initialization/ParameterInitializer.cpp
  Parameters/Initialization/ParameterInitializer.h
  Parameters/ParameterLayout.cpp
  Parameters/ParameterLayout.h
  Parameters/Weights/Weight.cpp
  Parameters/Weights/Weight.h
  Transformer/Attention/MultiHeadAttention.cpp
  Transformer/Attention/MultiHeadAttention.h
  Transformer/Attention/SelfAttention.cpp
  Transformer/Attention/SelfAttention.h
  Transformer/FeedForward/FeedForward.cpp
  Transformer/FeedForward/FeedForward.h
  Transformer/Normalization/LayerNormalization.cpp
  Transformer/Normalization/LayerNormalization.h
  Transformer/Residual/ResidualConnection.cpp
  Transformer/Residual/ResidualConnection.h
  Transformer/TransformerBlock/TransformerBlock.cpp
  Transformer/TransformerBlock/TransformerBlock.h
  Transformer/TransformerStack/TransformerStack.cpp
  Transformer/TransformerStack/TransformerStack.h
  Tokenization/Vocabulary.cpp
  Tokenization/Vocabulary.h
  Tokenization/Encoding.cpp
  Tokenization/Encoding.h
  Tokenization/Decoding.cpp
  Tokenization/Decoding.h
  Tokenization/Tokenizer.cpp
  Tokenization/Tokenizer.h
)

target_include_directories(AlaitakeModel PUBLIC "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeModel
  PUBLIC AlaitakeCore
  PRIVATE AlaitakeBuildOptions
)
