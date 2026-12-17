import os
import subprocess

def uromanize(input_string, uroman_path):
    """Convert text using the optional legacy Perl uroman implementation."""
    if not uroman_path:
        raise ValueError("A Perl uroman_path is required when the tokenizer cannot romanize itself.")
    script_path = os.path.join(uroman_path, "bin", "uroman.pl")
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Perl uroman script not found: {script_path}; install the Python uroman package instead.")

    command = ["perl", script_path]

    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Execute the perl command
    stdout, stderr = process.communicate(input=input_string.encode())

    if process.returncode != 0:
        raise ValueError(f"Error {process.returncode}: {stderr.decode()}")

    # Remove only the line ending; slicing a fixed character count could drop
    # the final romanized character when the Perl process emitted no newline.
    return stdout.decode().rstrip("\r\n")
