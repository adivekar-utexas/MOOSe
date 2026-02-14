
import pandas as pd
import os
import time

filename = "test_append.parquet"

if os.path.exists(filename):
    os.remove(filename)

df1 = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
df2 = pd.DataFrame({'a': [3], 'b': ['z']})

print("Writing first batch...")
df1.to_parquet(filename, engine='fastparquet')
stat1 = os.stat(filename)
print(f"File created. Size: {stat1.st_size} bytes, Inode: {stat1.st_ino}")

time.sleep(1)

print("Writing second batch with append=True...")
try:
    df2.to_parquet(filename, engine='fastparquet', append=True)
    stat2 = os.stat(filename)
    print(f"File updated. Size: {stat2.st_size} bytes, Inode: {stat2.st_ino}")
    
    if stat1.st_ino == stat2.st_ino:
        print("Inode matched (implies modification/append of same file structure, though parquet might still rewrite parts).")
    else:
        print("Inode changed (implies replacement).")
        
    read_df = pd.read_parquet(filename)
    print("\nRead back content:")
    print(read_df)
except Exception as e:
    print(f"Append failed: {e}")

if os.path.exists(filename):
    os.remove(filename)
