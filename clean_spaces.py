import os
import re

py_files = [
    'video_stream_analytics.py',
    'predict_custom.py',
    'app.py',
    'train_custom.py',
    'model.py',
    'benchmark.py'
]

for filename in py_files:
    if os.path.exists(filename):
        print(f"Fixing spaces in {filename}...")
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        
        content = re.sub(r'\s*\.\s*', '.', content)
        content = re.sub(r'\s*,\s*', ', ', content)
        content = re.sub(r'\s*:\s*', ': ', content)
        content = re.sub(r'\s*\(\s*', '(', content)
        content = re.sub(r'\s*\)\s*', ')', content)
        content = re.sub(r'\s*=\s*', ' = ', content)
        content = re.sub(r'\s*-\s*', ' - ', content)
        content = re.sub(r'\s*\+\s*', ' + ', content)
        content = re.sub(r'\s*\*\s*', ' * ', content)
        content = re.sub(r'\s*/\s*', ' / ', content)
        content = re.sub(r'\s*%\s*', ' % ', content)
        content = re.sub(r'\s*>\s*', ' > ', content)
        content = re.sub(r'\s*<\s*', ' < ', content)
        content = re.sub(r'\s*==\s*', ' == ', content)
        content = re.sub(r'\s*!=\s*', ' != ', content)
        content = re.sub(r'\s*->\s*', ' -> ', content)
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)

print("Done!")
