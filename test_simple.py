
import sys
print("Python version:", sys.version, file=sys.stderr)

try:
    import flask
    print("Flask imported!", file=sys.stderr)
    from flask import Flask
    app = Flask(__name__)
    print("App created!", file=sys.stderr)
    
    @app.route('/')
    def hello():
        return "Test Hello World!"
    
    print("Running app...", file=sys.stderr)
    app.run(debug=False, port=5000)
except Exception as e:
    print("ERROR:", str(e), file=sys.stderr)
    import traceback
    print(traceback.format_exc(), file=sys.stderr)
    sys.exit(1)
