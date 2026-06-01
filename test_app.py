
import sys
print("Starting app...", file=sys.stderr)
from flask import Flask

app = Flask(__name__)

@app.route("/")
def index():
    return "Hello World!"

print("Starting server...", file=sys.stderr)
app.run(debug=False, port=5000)
