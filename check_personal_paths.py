# Check the Git index without printing personal paths.
import re
import subprocess
import sys


def hits(data):
    # Normalize UTF-16 padding and escaped JSON separators.
    data = re.sub(rb"[\\/]+", b"/", data.replace(b"\0", b""))
    rule = rb"(?i:[a-z]:/(?:users|documents and settings)/|/onedrive(?: - [^/\r\n]+)?/)"
    rule += rb"|(?:^|[\s'\x22=:(\[])(?:/(?:Users|home)/|/mnt/[a-z]/[Uu]sers/)"
    return sum(bool(re.search(rule, line)) for line in data.splitlines())


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    files = lines = 0
    try:
        # Read staged blobs even if working files have since changed.
        for item in git("ls-files", "-sz", "--full-name").split(b"\0")[:-1]:
            meta, name = item.split(b"\t", 1)
            mode, oid, stage = meta.split()
            if stage != b"0":
                raise ValueError
            n = hits(name)
            if mode != b"160000":
                n += hits(git("cat-file", "blob", oid.decode()))
            lines += n
            files += bool(n)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Cannot check the staged files.")
        sys.exit(2)
    if files:
        sys.exit(f"Blocked | Matching lines {lines} | Files {files}")
    print("Personal path check passed.")
