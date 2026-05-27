import os
import re

regex = re.compile(r'(create_(task|optimizer|gradient|loss)_llm\s*\([^)]*?)(,\s*api_key=[^,)]+|\s*api_key=[^,)]+,\s*|\s*api_key=[^,)]+\s*)([^)]*\))')
regex2 = re.compile(r'(create_(task|optimizer|gradient|loss)_llm\s*\([^)]*?)(,\s*limits=[^,)]+|\s*limits=[^,)]+,\s*|\s*limits=[^,)]+\s*)([^)]*\))')

def process_file(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    new_content = content
    while True:
        m = regex.search(new_content)
        if not m: break
        new_content = new_content[:m.start(3)] + new_content[m.end(3):]
        
    while True:
        m = regex2.search(new_content)
        if not m: break
        new_content = new_content[:m.start(3)] + new_content[m.end(3):]

    if new_content != content:
        print(f'Updated {path}')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(new_content)

for root, dirs, files in os.walk('.'):
    for file in files:
        if file.endswith('.py') or file.endswith('.ipynb'):
            path = os.path.join(root, file)
            process_file(path)
