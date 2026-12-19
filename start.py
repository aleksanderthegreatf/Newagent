import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from huggingface.app import demo

demo.launch(server_name="0.0.0.0",
            server_port=int(os.environ.get("PORT", 10000)))
