#pragma once

#include "Alaitake/API/Types.h"
#include "Core/Result.h"

#include <string>
#include <vector>

namespace alaitake::api {

// Formats a validated chat conversation into a deterministic plain-text
// prompt. This is not an instruction-tuned chat template: it makes Alaitake's
// continuation model usable through a conversational API by prefixing roles
// and ending with an open assistant turn.
::alaitake::Result<std::string> FormatConversationPrompt(
    const std::vector<ChatMessage>& messages);

}  // namespace alaitake::api
