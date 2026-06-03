
from flask import Flask, render_template

app = Flask(__name__, static_folder="static", template_folder="templates")

@app.route("/")
def index():
    return "<h1>Hello Flask!</h1><p>The server is working perfectly!</p>"

if __name__ == "__main__":
    print("✅ Simple test server starting at http://127.0.0.1:5000")
    app.run(debug=False, port=5000, use_reloader=False)
