import ollama

MODEL = "qwen2.5:3b"


def main() -> None:
    messages = [
        {"role": "system", "content": "You are a concise, helpful technical assistant."}
    ]

    print(f"Chatting with {MODEL} (type 'exit' to quit)\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user_input})
        print("AI: ", end="", flush=True)

        full_reply = ""
        for chunk in ollama.chat(model=MODEL, messages=messages, stream=True):
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            full_reply += token

        print("\n")
        messages.append({"role": "assistant", "content": full_reply})


if __name__ == "__main__":
    main()
