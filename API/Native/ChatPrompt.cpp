#include "API/Native/ChatPrompt.h"

#include "Core/Status.h"

#include <string>
#include <vector>

namespace alaitake::api {

::alaitake::Result<std::string> FormatConversationPrompt(
    const std::vector<ChatMessage>& messages) {
    if (messages.empty()) {
        return ::alaitake::Result<std::string>::Failure(Status::Failure(
            ::alaitake::ErrorCode::InvalidArgument,
            "Chat request must contain at least one message"));
    }

    bool systemSeen = false;
    bool expectUser = true;
    std::size_t conversationMessages = 0U;
    for (std::size_t index = 0U; index < messages.size(); ++index) {
        const ChatMessage& message = messages[index];
        if (message.content.empty()) {
            return ::alaitake::Result<std::string>::Failure(Status::Failure(
                ::alaitake::ErrorCode::InvalidArgument,
                "Chat message content must not be empty"));
        }
        if (message.role == ChatRole::System) {
            if (index != 0U || systemSeen) {
                return ::alaitake::Result<std::string>::Failure(Status::Failure(
                    ::alaitake::ErrorCode::InvalidArgument,
                    "A system message is only allowed as the first message"));
            }
            systemSeen = true;
            continue;
        }
        if (expectUser && message.role != ChatRole::User) {
            return ::alaitake::Result<std::string>::Failure(Status::Failure(
                ::alaitake::ErrorCode::InvalidArgument,
                "Conversation must start with a user message"));
        }
        if (!expectUser && message.role != ChatRole::Assistant) {
            return ::alaitake::Result<std::string>::Failure(Status::Failure(
                ::alaitake::ErrorCode::InvalidArgument,
                "Consecutive user messages are not allowed"));
        }
        ++conversationMessages;
        expectUser = !expectUser;
    }

    if (conversationMessages == 0U) {
        return ::alaitake::Result<std::string>::Failure(Status::Failure(
            ::alaitake::ErrorCode::InvalidArgument,
            "Chat request must contain a user message"));
    }
    if (expectUser) {
        return ::alaitake::Result<std::string>::Failure(Status::Failure(
            ::alaitake::ErrorCode::InvalidArgument,
            "Chat conversation must end with a user message"));
    }

    std::string prompt;
    for (const ChatMessage& message : messages) {
        switch (message.role) {
            case ChatRole::System:
                prompt += "System: ";
                break;
            case ChatRole::User:
                prompt += "User: ";
                break;
            case ChatRole::Assistant:
                prompt += "Assistant: ";
                break;
        }
        prompt += message.content;
        prompt += '\n';
    }
    prompt += "Assistant:";
    return ::alaitake::Result<std::string>::Success(std::move(prompt));
}

}  // namespace alaitake::api
