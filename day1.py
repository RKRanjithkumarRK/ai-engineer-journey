import os
import time
import logging
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── LOGGING SETUP ──────────────────────────────────────────
# logging is Python's built-in system for saving messages to files
# basicConfig sets up the global logger with our preferences
logging.basicConfig(
    filename="llm_logs.txt",        # save to this file
    level=logging.INFO,             # save INFO level and above
    format="%(asctime)s | %(message)s",  # timestamp | message
    datefmt="%Y-%m-%d %H:%M:%S"    # how the timestamp looks
)

def ask_llm(prompt: str) -> str:
    """Send a prompt, return full response, log everything."""

    start = time.time()

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.choices[0].message.content
    duration = round(time.time() - start, 2)

    # Log to file — this writes one line to llm_logs.txt
    logging.info(f"PROMPT: {prompt}")
    logging.info(f"RESPONSE: {answer}")
    logging.info(f"TIME: {duration}s")
    logging.info("-" * 60)  # separator line between requests

    return answer


def ask_llm_streaming(prompt: str) -> str:
    """Stream response word by word, log everything, return full text."""

    start = time.time()
    full_response = ""   # we collect the full text here
    first_chunk = True

    stream = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt}
        ],
        stream=True
    )

    for chunk in stream:
        text_piece = chunk.choices[0].delta.content
        if text_piece is not None:
            if first_chunk:
                print(f"[First token: {time.time() - start:.2f}s]\n")
                first_chunk = False
            print(text_piece, end="", flush=True)
            full_response += text_piece  # build up complete response

    print()

    duration = round(time.time() - start, 2)

    # Log the complete interaction
    logging.info(f"PROMPT: {prompt}")
    logging.info(f"RESPONSE: {full_response}")
    logging.info(f"TIME: {duration}s")
    logging.info("-" * 60)

    return full_response  # now returns the text too


if __name__ == "__main__":
    print("Ask 1:")
    ask_llm_streaming("What is a large language model in 2 sentences?")

    print("\nAsk 2:")
    ask_llm_streaming("What is Python used for in 2 sentences?")

    print("\nAsk 3:")
    ask_llm_streaming("What is an API in 2 sentences?")

    print("\n✓ Done. Open llm_logs.txt to see all 3 requests logged.")