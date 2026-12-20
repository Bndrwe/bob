"""Conservative lexical index for Graphify. Candidate calls require source review."""
import json, re
from pathlib import Path

nodes, edges, names = [], [], {}
for file in sorted(Path('src').rglob('*.rt')):
    src = file.read_text()
    matches = list(re.finditer(r'(?m)^\s*(?:pub )?fn (\w+)\b', src))
    for i, match in enumerate(matches):
        start = match.start(1)
        name = match[1]
        ident = f"{file}:{src.count(chr(10),0,start)+1}:{name}"
        names.setdefault(name, []).append(ident)
        nodes.append(dict(id=ident,label=name,source_file=str(file),file_type="code",
                          body=src[match.end():matches[i+1].start() if i+1<len(matches) else None]))
for node in nodes:
    body = re.sub(r'//[^\n]*|"(?:\\.|[^"\\])*"', '', node.pop('body'))
    for name in sorted(set(re.findall(r'\b(\w+)\s*\(',body))):
        targets = names.get(name, [])
        if len(targets)==1 and targets[0]!=node['id']:
            edges.append(dict(source=node['id'],target=targets[0],relation='possible_call',confidence='INFERRED'))
out = Path('graphify-out')
out.mkdir(exist_ok=True)
(out/'graph.json').write_text(json.dumps(dict(directed=True,multigraph=False,nodes=nodes,links=edges)))
print(len(nodes),len(edges))
