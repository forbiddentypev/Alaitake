#pragma once

#include <cmath>
#include <string>
#include <string_view>

namespace alaitake::tests {

using TestFunction = void (*)();

class TestRegistrar {
public:
    TestRegistrar(const char* name, TestFunction function);
};

void RecordFailure(const char* file, int line, std::string_view message);

void ExpectTrue(bool condition,
                std::string_view expression,
                const char* file,
                int line);

void ExpectFalse(bool condition,
                 std::string_view expression,
                 const char* file,
                 int line);

template <typename Left, typename Right>
void ExpectEqual(const Left& left,
                 const Right& right,
                 std::string_view leftExpression,
                 std::string_view rightExpression,
                 const char* file,
                 int line) {
    if (!(left == right)) {
        std::string message = "Expected equal: ";
        message.append(leftExpression);
        message.append(" == ");
        message.append(rightExpression);
        RecordFailure(file, line, message);
    }
}

template <typename Actual, typename Expected>
void ExpectNear(Actual actual,
                Expected expected,
                double tolerance,
                std::string_view actualExpression,
                std::string_view expectedExpression,
                const char* file,
                int line) {
    const double actualValue = static_cast<double>(actual);
    const double expectedValue = static_cast<double>(expected);
    const double difference = std::fabs(actualValue - expectedValue);
    if (!(difference <= tolerance)) {
        std::string message = "Expected ";
        message.append(actualExpression);
        message.append(" (");
        message.append(std::to_string(actualValue));
        message.append(") to be near ");
        message.append(expectedExpression);
        message.append(" (");
        message.append(std::to_string(expectedValue));
        message.append(") within ");
        message.append(std::to_string(tolerance));
        RecordFailure(file, line, message);
    }
}

int RunAllTests();

}  // namespace alaitake::tests

#define ALAITAKE_TEST_CASE(Name)                                                        \
    static void Name();                                                                 \
    static const ::alaitake::tests::TestRegistrar Name##Registrar(#Name, &Name);        \
    static void Name()

#define ALAITAKE_EXPECT_TRUE(Expression)                                                \
    ::alaitake::tests::ExpectTrue(static_cast<bool>(Expression), #Expression, __FILE__,  \
                                  __LINE__)

#define ALAITAKE_EXPECT_FALSE(Expression)                                               \
    ::alaitake::tests::ExpectFalse(static_cast<bool>(Expression), #Expression,           \
                                   __FILE__, __LINE__)

#define ALAITAKE_EXPECT_EQ(Left, Right)                                                 \
    ::alaitake::tests::ExpectEqual((Left), (Right), #Left, #Right, __FILE__, __LINE__)

#define ALAITAKE_EXPECT_NEAR(Actual, Expected, Tolerance)                               \
    ::alaitake::tests::ExpectNear((Actual), (Expected), (Tolerance), #Actual,           \
                                  #Expected, __FILE__, __LINE__)
