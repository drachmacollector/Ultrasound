"""Anatomy or Acquisition? study code.

Importing any ``src.*`` module first runs this file. It
* disables albumentations' import-time version check, which makes a network request (the study pins
  albumentations==2.0.8);
* stops scripts from crashing when Windows output is redirected to a file: characters such as a minus
  sign or a Greek letter that the console code page lacks are replaced instead.
"""
import os
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")
