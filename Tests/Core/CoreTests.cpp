#include "Core/Assert.h"
#include "Core/Log.h"
#include "Core/Platform.h"
#include "Core/Status.h"
#include "Tests/TestHarness.h"

#include <sstream>
#include <string>
#include <string_view>

using namespace alaitake;

ALAITAKE_TEST_CASE(PlatformReportsKnownTarget) {
    const OperatingSystem operatingSystem = DetectOperatingSystem();
    const Architecture architecture = DetectArchitecture();

    ALAITAKE_EXPECT_TRUE(operatingSystem != OperatingSystem::Unknown);
    ALAITAKE_EXPECT_TRUE(architecture != Architecture::Unknown);
    ALAITAKE_EXPECT_TRUE(ToString(operatingSystem) != std::string_view("Unknown"));
    ALAITAKE_EXPECT_TRUE(ToString(architecture) != std::string_view("Unknown"));
    ALAITAKE_EXPECT_TRUE(!CompilerName().empty());
    ALAITAKE_EXPECT_TRUE(CppStandardName() != std::string_view("Unknown"));
    ALAITAKE_EXPECT_TRUE(PointerSize() == 4U || PointerSize() == 8U);

#if defined(NDEBUG)
    ALAITAKE_EXPECT_FALSE(IsDebugBuild());
#else
    ALAITAKE_EXPECT_TRUE(IsDebugBuild());
#endif

    const std::string summary = PlatformSummary();
    ALAITAKE_EXPECT_TRUE(summary.find(std::string(ToString(operatingSystem))) != std::string::npos);
    ALAITAKE_EXPECT_TRUE(summary.find(std::string(ToString(architecture))) != std::string::npos);
    ALAITAKE_EXPECT_TRUE(summary.find(std::string(CompilerName())) != std::string::npos);
}

ALAITAKE_TEST_CASE(StatusRepresentsSuccessAndFailure) {
    const Status success = Status::Ok();
    ALAITAKE_EXPECT_TRUE(success.IsOk());
    ALAITAKE_EXPECT_TRUE(static_cast<bool>(success));
    ALAITAKE_EXPECT_EQ(success.Code(), ErrorCode::Ok);
    ALAITAKE_EXPECT_EQ(success.ToString(), std::string("Ok"));

    const Status failure = Status::Failure(ErrorCode::InvalidArgument, "bad input");
    ALAITAKE_EXPECT_FALSE(failure.IsOk());
    ALAITAKE_EXPECT_FALSE(static_cast<bool>(failure));
    ALAITAKE_EXPECT_EQ(failure.Code(), ErrorCode::InvalidArgument);
    ALAITAKE_EXPECT_EQ(failure.Message(), std::string("bad input"));
    ALAITAKE_EXPECT_EQ(failure.ToString(), std::string("InvalidArgument: bad input"));

    const Status normalized = Status::Failure(ErrorCode::Ok, "unexpected");
    ALAITAKE_EXPECT_EQ(normalized.Code(), ErrorCode::InternalError);
    ALAITAKE_EXPECT_TRUE(normalized.Message().find("non-Ok") != std::string::npos);
    ALAITAKE_EXPECT_EQ(ToString(static_cast<ErrorCode>(999)), std::string_view("Unknown"));
    ALAITAKE_EXPECT_EQ(ToString(ErrorCode::OutOfMemory), std::string_view("OutOfMemory"));
}

ALAITAKE_TEST_CASE(LoggerFiltersAndFormatsMessages) {
    std::ostringstream output;
    Logger logger(output, LogLevel::Warn);

    ALAITAKE_EXPECT_FALSE(logger.ShouldLog(LogLevel::Info));
    ALAITAKE_EXPECT_TRUE(logger.ShouldLog(LogLevel::Warn));
    ALAITAKE_EXPECT_EQ(logger.GetLevel(), LogLevel::Warn);

    logger.Info("ignored message");
    logger.Warn("visible message");

    const std::string text = output.str();
    ALAITAKE_EXPECT_TRUE(text.find("ignored message") == std::string::npos);
    ALAITAKE_EXPECT_TRUE(text.find("[WARN] visible message\n") != std::string::npos);

    logger.SetLevel(LogLevel::Debug);
    ALAITAKE_EXPECT_TRUE(logger.ShouldLog(LogLevel::Debug));
    logger.SetLevel(LogLevel::Off);
    ALAITAKE_EXPECT_FALSE(logger.ShouldLog(LogLevel::Critical));

    ALAITAKE_EXPECT_EQ(ToString(LogLevel::Critical), std::string_view("CRITICAL"));
    ALAITAKE_EXPECT_EQ(ToString(LogLevel::Trace), std::string_view("TRACE"));
    ALAITAKE_EXPECT_EQ(ToString(static_cast<LogLevel>(999)), std::string_view("UNKNOWN"));
}

ALAITAKE_TEST_CASE(AssertionMacroAllowsSatisfiedConditions) {
    ALAITAKE_ASSERT(true);
    ALAITAKE_ASSERT_MESSAGE(1 + 1 == 2, "arithmetic must hold");
}
