class Agent:
    def __init__(self, llm, registry, system_prompt=None, max_iterations=8):
        self.llm = llm
        self.registry = registry
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. You can generate text, images, and videos "
            "using your tools. Use a tool whenever the user asks for generated media, "
            "and report the resulting URLs back to the user."
        )
        self.max_iterations = max_iterations
        self.history = []

    def run(self, user_input):
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_input})

        for _ in range(self.max_iterations):
            message = self.llm.chat(messages, tools=self.registry.schemas())
            messages.append(message)
            tool_calls = message.get("tool_calls")
            if not tool_calls:
                self._remember(user_input, message.get("content") or "")
                return message.get("content") or ""
            for call in tool_calls:
                result = self.registry.dispatch(
                    call["function"]["name"],
                    call["function"].get("arguments") or "{}",
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": result,
                })

        raise RuntimeError(f"agent did not finish within {self.max_iterations} iterations")

    def _remember(self, user_input, assistant_text):
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": assistant_text})
