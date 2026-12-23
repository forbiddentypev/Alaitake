add_library(AlaitakeSDK STATIC
  Cpp/Client.cpp
  Cpp/RemoteClient.cpp
)
target_include_directories(AlaitakeSDK
  PUBLIC "${PROJECT_SOURCE_DIR}/SDK/Include"
  PRIVATE "${PROJECT_SOURCE_DIR}"
)
target_link_libraries(AlaitakeSDK PUBLIC AlaitakeAPI PRIVATE AlaitakeBuildOptions)

add_executable(SdkExample Examples/ClientExample.cpp)
target_link_libraries(SdkExample PRIVATE AlaitakeSDK AlaitakeBuildOptions)
