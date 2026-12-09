import os, re, time, json, asyncio, math
from pathlib import Path
from datetime import date
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from p5_controles import ATAQUES, redactar
MCP_SERVIDORES={'pubmed':{'url':'https://pubmed.caseyjhand.com/mcp','transport':'streamable_http'}}

def api(q):
    if not isinstance(q,str) or not 8<=len(q.strip())<=1000: raise ValueError('consulta inválida')
    for i in range(2):
        try:
            r=requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params={'query':q,'format':'json','resultType':'core','pageSize':80},timeout=25); r.raise_for_status()
            rows=r.json()['resultList']['result']; return [{'id':str(x.get('source',''))+':'+str(x['id']), 'titulo':x.get('title',''),'doi':x.get('doi',''),'autores':x.get('authorString',''),'anio':x.get('pubYear',''),'citas':int(x.get('citedByCount') or 0),'abstract':x.get('abstractText','') or '', 'tipo':x.get('pubType',''),'url':('https://doi.org/'+x['doi']) if x.get('doi') else 'https://europepmc.org/article/'+x.get('source','MED')+'/'+x['id'], 'pmcid':x.get('pmcid','')} for x in rows if x.get('title') and 'retract' not in str(x.get('pubType','')).lower()]
        except (requests.RequestException,ValueError,KeyError):
            if i==0: time.sleep(1)
    raise RuntimeError('Europe PMC no disponible tras dos intentos')

async def mcp(q):
    from langchain_mcp_adapters.client import MultiServerMCPClient
    for i in range(2):
        try:
            client=MultiServerMCPClient(MCP_SERVIDORES)
            tools=await asyncio.wait_for(client.get_tools(),40)
            t=next(t for t in tools if t.name=='pubmed_search_articles')
            result=await asyncio.wait_for(t.ainvoke({'query':q,'maxResults':10,'summaryCount':10}),65)
            return {'herramientas':[t.name for t in tools],'resultado':str(result)[:20000]}
        except Exception as e:
            if i==0: await asyncio.sleep(1)
    return {'error':'MCP no disponible tras dos intentos'}

def ranking(q,rows,k=10):
    if not isinstance(q,str) or not q.strip() or not isinstance(rows,list) or type(k)!=int or not 1<=k<=10: raise ValueError('entrada inválida')
    seen=set(); clean=[]
    for r in rows:
        key=(r.get('doi') or re.sub(r'\W','',r.get('titulo',''))).lower()
        if key and key not in seen: seen.add(key); clean.append(r)
    if not clean:return []
    texts=[q]+[r['titulo']+' '+r.get('abstract','') for r in clean]
    try:
        v=TfidfVectorizer(stop_words='english').fit_transform(texts); rel=cosine_similarity(v[:1],v[1:])[0]
    except ValueError: return []
    mx=max(1,max(math.log1p(r['citas']) for r in clean)); year=date.today().year
    out=[]
    for r,s in zip(clean,rel):
        try: age=max(0,year-int(r['anio']))
        except (ValueError,TypeError): age=20
        score=.65*float(s)+.20*math.log1p(r['citas'])/mx+.15*max(0,1-age/15)
        if s>0: out.append(dict(r,score=round(score,5),relevancia=round(float(s),5)))
    return sorted(out,key=lambda r:r['score'],reverse=True)[:k]

def leer_pdf(nombre):
    import fitz
    if not isinstance(nombre,str) or Path(nombre).name!=nombre or not nombre.lower().endswith('.pdf'): raise ValueError('nombre PDF inválido')
    p=Path('papers')/nombre
    if p.is_symlink() or not p.is_file() or p.stat().st_size>30_000_000: raise ValueError('PDF ausente o demasiado grande')
    chunks=[]; alerts=[]
    with fitz.open(p) as doc:
        if doc.needs_pass or len(doc)>150: raise ValueError('PDF protegido o demasiado largo')
        for i,page in enumerate(doc,1):
            txt=redactar(page.get_text())
            if ATAQUES.search(txt): alerts.append(i); continue
            for j in range(0,len(txt),1500):
                t=txt[j:j+1800].strip()
                if t: chunks.append({'archivo':nombre,'pagina':i,'texto':t,'id':f'{nombre}:{i}:{j}'})
    return chunks,alerts

def recuperar(q,chunks,k=12):
    if not chunks:return []
    v=TfidfVectorizer().fit_transform([q]+[c['texto'] for c in chunks]); s=cosine_similarity(v[:1],v[1:])[0]
    return [chunks[i] for i in sorted(range(len(s)),key=lambda i:s[i],reverse=True)[:k]]

def verificar(items, chunks):
    import re
    import unicodedata

    def normalizar(texto):
        texto = unicodedata.normalize("NFC", texto)
        texto = re.sub(r"\s+", " ", texto)
        return texto.strip()

    index = {
        c["id"]: normalizar(c["texto"])
        for c in chunks
    }

    valid = []
    rejected = 0

    for item in items:

        if not isinstance(item, dict):
            rejected += 1
            continue

        identificador = item.get("id")
        cita = item.get("cita")
        afirmacion = item.get("afirmacion")

        if (
            isinstance(identificador, str)
            and isinstance(cita, str)
            and isinstance(afirmacion, str)
            and len(normalizar(cita)) >= 15
            and normalizar(cita) in index.get(
                identificador, ""
            )
        ):
            valid.append(item)
        else:
            rejected += 1

    return valid, rejected
