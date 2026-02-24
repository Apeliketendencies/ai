
from misaki import espeak
try:
    g2p = espeak.EspeakG2P(language='en-us')
    res = g2p('Hello world')
    print(f"Type: {type(res)}")
    print(f"Length: {len(res)}")
    print(f"Content: {res}")
except Exception as e:
    print(f"Error: {e}")
