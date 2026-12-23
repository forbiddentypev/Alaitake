#include "Core/Log.h"

#include <ostream>

namespace alaitake {

std::string_view ToString(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Trace:
            return "TRACE";
        case LogLevel::Debug:
            return "DEBUG";
        case LogLevel::Info:
            return "INFO";
        case LogLevel::Warn:
            return "WARN";
        case LogLevel::Error:
            return "ERROR";
        case LogLevel::Critical:
            return "CRITICAL";
        case LogLevel::Off:
            return "OFF";
    }
    return "UNKNOWN";
}

Logger::Logger(std::ostream& output, LogLevel minimumLevel)
    : mOutput(output), mMinimumLevel(minimumLevel) {}

void Logger::SetLevel(LogLevel level) noexcept {
    mMinimumLevel = level;
}

LogLevel Logger::GetLevel() const noexcept {
    return mMinimumLevel;
}

bool Logger::ShouldLog(LogLevel level) const noexcept {
    if (level == LogLevel::Off || mMinimumLevel == LogLevel::Off) {
        return false;
    }
    return static_cast<int>(level) >= static_cast<int>(mMinimumLevel);
}

void Logger::Log(LogLevel level, std::string_view message) {
    if (!ShouldLog(level)) {
        return;
    }
    mOutput << '[' << ToString(level) << "] " << message << '\n';
    mOutput.flush();
}

void Logger::Trace(std::string_view message) {
    Log(LogLevel::Trace, message);
}

void Logger::Debug(std::string_view message) {
    Log(LogLevel::Debug, message);
}

void Logger::Info(std::string_view message) {
    Log(LogLevel::Info, message);
}

void Logger::Warn(std::string_view message) {
    Log(LogLevel::Warn, message);
}

void Logger::Error(std::string_view message) {
    Log(LogLevel::Error, message);
}

void Logger::Critical(std::string_view message) {
    Log(LogLevel::Critical, message);
}

}  // namespace alaitake
