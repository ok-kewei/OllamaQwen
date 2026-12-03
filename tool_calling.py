import platform
import shutil
import ollama

MODEL = "qwen3.5:4b"


def get_disk_usage(path: str = "/") -> str:
    """Return total, used, and free disk space in GB for a given filesystem path."""
    total, used, free = shutil.disk_usage(path)
    gb = 2**30
    return (
        f"Path: {path} | Total: {total // gb} GB, "
        f"Used: {used // gb} GB, Free: {free // gb} GB"
    )


def get_system_info() -> str:
    """Return basic OS and Python runtime details of the local machine."""
    return f"OS: {platform.system()} {platform.release()} ({platform.machine()}), Python: {platform.python_version()}"


AVAILABLE_TOOLS = {
    "get_disk_usage": get_disk_usage,
    "get_system_info": get_system_info,
}


def run_agent(user_prompt: str) -> None:
    messages = [{"role": "user", "content": user_prompt}]

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        tools=list(AVAILABLE_TOOLS.values()),
    )

    messages.append(response["message"])

    tool_calls = response["message"].get("tool_calls")
    if tool_calls:
        for call in tool_calls:
            fn_name = call["function"]["name"]
            fn_args = call["function"].get("arguments", {})

            print(f"[Tool Call] {fn_name}({fn_args})")
            tool_fn = AVAILABLE_TOOLS.get(fn_name)

            if tool_fn:
                result = tool_fn(**fn_args)
                print(f"[Tool Output] {result}\n")
                messages.append({"role": "tool", "content": str(result)})

        final_response = ollama.chat(model=MODEL, messages=messages)
        print("AI:", final_response["message"]["content"])
    else:
        print("AI:", response["message"]["content"])


if __name__ == "__main__":
    run_agent("Check my disk usage on '/' and tell me what OS I am running.")
