#include "Tests/TestHarness.h"

#include <iostream>
#include <string>
#include <vector>

namespace alaitake::tests {
namespace {

struct TestCase {
    const char* name;
    TestFunction function;
};

std::vector<TestCase>& Registry() {
    static std::vector<TestCase> registry;
    return registry;
}

int& FailureCount() {
    static int failureCount = 0;
    return failureCount;
}

}  // namespace

TestRegistrar::TestRegistrar(const char* name, TestFunction function) {
    Registry().push_back(TestCase{name, function});
}

void RecordFailure(const char* file, int line, std::string_view message) {
    ++FailureCount();
    std::cerr << "    " << (file != nullptr ? file : "<unknown>") << ':' << line << ": "
              << message << '\n';
}

void ExpectTrue(bool condition,
                std::string_view expression,
                const char* file,
                int line) {
    if (!condition) {
        std::string message = "Expected true: ";
        message.append(expression);
        RecordFailure(file, line, message);
    }
}

void ExpectFalse(bool condition,
                 std::string_view expression,
                 const char* file,
                 int line) {
    if (condition) {
        std::string message = "Expected false: ";
        message.append(expression);
        RecordFailure(file, line, message);
    }
}

int RunAllTests() {
    const std::vector<TestCase>& tests = Registry();
    std::cout << "Running " << tests.size() << " test case(s)\n";

    int failedTests = 0;
    for (const TestCase& test : tests) {
        const int failuresBefore = FailureCount();
        test.function();
        const int failures = FailureCount() - failuresBefore;
        if (failures == 0) {
            std::cout << "[PASS] " << test.name << '\n';
        } else {
            std::cout << "[FAIL] " << test.name << " (" << failures << " failure(s))\n";
            ++failedTests;
        }
    }

    std::cout << tests.size() << " test(s), " << failedTests << " failed\n";
    return failedTests == 0 ? 0 : 1;
}

}  // namespace alaitake::tests

int main() {
    return alaitake::tests::RunAllTests();
}
