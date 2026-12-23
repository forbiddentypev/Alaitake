add_library(AlaitakeModel STATIC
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
