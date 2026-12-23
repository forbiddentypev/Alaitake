#pragma once

#include <iosfwd>
#include <string_view>

namespace alaitake {

enum class LogLevel {
    Trace = 0,
    Debug,
    Info,
    Warn,
    Error,
    Critical,
    Off,
};

std::string_view ToString(LogLevel level) noexcept;

class Logger {
public:
    explicit Logger(std::ostream& output, LogLevel minimumLevel = LogLevel::Info);

    void SetLevel(LogLevel level) noexcept;
    LogLevel GetLevel() const noexcept;
    bool ShouldLog(LogLevel level) const noexcept;

    void Log(LogLevel level, std::string_view message);
    void Trace(std::string_view message);
    void Debug(std::string_view message);
    void Info(std::string_view message);
    void Warn(std::string_view message);
    void Error(std::string_view message);
    void Critical(std::string_view message);

private:
    std::ostream& mOutput;
    LogLevel mMinimumLevel;
};

}  // namespace alaitake
