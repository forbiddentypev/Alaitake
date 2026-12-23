find_package(Threads REQUIRED)

add_library(AlaitakeAPI STATIC
  HTTP/HttpServer.cpp
  HTTP/Transport.cpp
  Serialization/Contract.cpp
  Native/ApiTypes.cpp
  Native/ChatPrompt.cpp
  Native/ChatPrompt.h
  Native/Runtime.cpp
  Serialization/Json.cpp
  Serialization/Json.h
)
target_include_directories(AlaitakeAPI PUBLIC "${PROJECT_SOURCE_DIR}/API/Include" PRIVATE "${PROJECT_SOURCE_DIR}")
target_link_libraries(AlaitakeAPI PRIVATE AlaitakeRuntime AlaitakeBuildOptions Threads::Threads)
