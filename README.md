# Quantum Algorithms

## Start the server

uvicorn api:app --port 8001 &
sleep 3 && curl -s http://localhost:8001/ | python3 -m json.tool && curl -s http://localhost:8001/circuit/qft/3 | python3 -c "import json,sys; d=json.load(sys.stdin); print('depth:', d['depth']); print('gates:', d['gate_counts'])"