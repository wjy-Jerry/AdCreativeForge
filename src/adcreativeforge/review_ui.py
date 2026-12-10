"""Build an offline review interface from a blinded package without method metadata."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import shutil


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Creative review</title>
<style>
:root{font:16px system-ui;color:#152233;background:#f4f7fa}body{margin:32px auto;padding:0 16px;max-width:960px}h1{font-size:1.8rem}
article{background:white;padding:20px;border-radius:14px;border:1px solid #d4dee7}main{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
figure{margin:0}img{width:100%;aspect-ratio:1;object-fit:contain;background:#f8fafc}figcaption,summary{font-weight:650}
fieldset{border:0;border-bottom:1px solid #e3e9ef;padding:10px 0;margin:0}legend{font-weight:600}label{margin-right:18px}
button,input,textarea{font:inherit}button{border:1px solid #9aaebf;background:white;padding:8px 14px;border-radius:7px;cursor:pointer;margin:8px 4px 0 0}
button#export{background:#1a5b85;color:white}.top{display:flex;gap:16px;align-items:center;flex-wrap:wrap}textarea{display:block;width:100%;box-sizing:border-box;margin-top:8px}
</style>
<h1>Creative review</h1>
<p>Review each candidate independently. Use the reference for product identity and the brief for creative fit. Choose a tie when the difference is unclear.</p>
<div class="top"><label>Anonymous reviewer ID <input id="reviewer" maxlength="48" placeholder="Assigned study ID"></label><span id="progress" role="status"></span></div>
<article><p id="brief"></p><main><figure><img id="reference" alt="Source product"><figcaption>Reference</figcaption></figure><figure><img id="left" alt="Candidate A"><figcaption>A</figcaption></figure><figure><img id="right" alt="Candidate B"><figcaption>B</figcaption></figure></main>
<form id="ratings"></form><label>Notes <textarea id="reason" rows="2" maxlength="400"></textarea></label>
<button id="previous">Previous</button><button id="next">Next</button><button id="export">Export ratings CSV</button></article>
<script type="application/json" id="cases">__CASES__</script>
<script>
const cases=JSON.parse(document.getElementById('cases').textContent), el=id=>document.getElementById(id);
const dimensions=['identity','creative','overall']; let order=cases.slice(), position=0, current={};
const reviewer=()=>el('reviewer').value.trim();
const key=()=> 'acf-review-__STUDY__-'+reviewer();
function persist(){ if (!reviewer()) return; try{ localStorage.setItem(key(), JSON.stringify(current)); }catch(_){} }
function shuffle(text){
  let state=2166136261; for(const c of text) state=Math.imul(state^c.charCodeAt(0),16777619)>>>0;
  let values=cases.slice(); for(let i=values.length-1;i>0;i--){ state=(Math.imul(state,1664525)+1013904223)>>>0; const j=state%(i+1); [values[i],values[j]]=[values[j],values[i]]; } return values;
}
function progress(){const completed=Object.values(current).filter(r=>dimensions.every(d=>r[d])).length; el('progress').textContent=`${position+1} of ${order.length} · ${completed} complete`;}
function show(){
  const item=order[position], saved=current[item.id]||{};
  el('brief').textContent=item.brief; el('reference').src=item.id+'-ref.png'; el('left').src=item.id+'-left.png'; el('right').src=item.id+'-right.png';
  const form=el('ratings'); form.replaceChildren();
  for(const d of dimensions){
    const group=document.createElement('fieldset'), title=document.createElement('legend');
    title.textContent=({identity:'Product identity',creative:'Creative quality',overall:'Overall preference'})[d]; group.append(title);
    for(const [value,label] of [['left','A'],['right','B'],['tie','Tie']]){
      const wrap=document.createElement('label'), input=document.createElement('input');
      input.type='radio'; input.name=d; input.value=value; input.checked=saved[d]===value;
      input.onchange=()=>{ current[item.id]={...current[item.id],[d]:value}; persist(); progress(); };
      wrap.append(input,document.createTextNode(' '+label)); group.append(wrap);
    } form.append(group);
  }
  el('reason').value=saved.reason||''; el('reason').oninput=()=>{ current[item.id]={...current[item.id],reason:el('reason').value}; persist(); };
  el('previous').disabled=position===0; el('next').disabled=position===order.length-1; progress();
}
el('reviewer').onchange=()=>{ order=shuffle(reviewer()); position=0; try{current=JSON.parse(localStorage.getItem(key())||'{}');}catch(_){current={};} show(); };
el('previous').onclick=()=>{ if(position>0) position--; show(); }; el('next').onclick=()=>{ if(position+1<order.length) position++; show(); };
el('export').onclick=()=>{
  if(!reviewer()){ el('reviewer').focus(); return; }
  const completed=Object.entries(current).filter(([_,r])=>dimensions.every(d=>r[d]));
  const escape=value=>'"'+String(value).replaceAll('"','""')+'"';
  const header=['pair_id','reviewer','identity','creative','overall','reason'];
  const csv=[header,...completed.map(([id,r])=>[id,reviewer(),...dimensions.map(d=>r[d]),r.reason||''])].map(row=>row.map(escape).join(',')).join('\\r\\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a'); a.href=url; a.download='creative-ratings.csv'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),2000);
}; show();
</script><p>Reference photographs by Amazon.com, Amazon Berkeley Objects, CC BY 4.0.</p></html>"""


def make_packet(source, destination, study):
    source, destination = Path(source), Path(destination)
    with (source / "ratings-template.csv").open(encoding="utf-8", newline="") as stream:
        ids = [row["pair_id"] for row in csv.DictReader(stream)]
    if not ids or len(set(ids)) != len(ids) or not all(i.isalnum() for i in ids):
        raise ValueError("Expected unique anonymous pair IDs")
    destination.mkdir(parents=True, exist_ok=False)
    for token in ids:
        for role in ("ref", "left", "right"):
            name = f"{token}-{role}.png"
            shutil.copyfile(source / name, destination / name)
    cases = [{"id": token, "brief": "Present the same product in a warm, clean stone retail setting."} for token in ids]
    payload = json.dumps(cases, ensure_ascii=True).replace("<", "\\u003c")
    (destination / "index.html").write_text(PAGE.replace("__CASES__", payload).replace("__STUDY__", study), encoding="utf-8")
    return len(ids)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    print(make_packet(args.source, args.output, args.study))


if __name__ == "__main__":
    main()
