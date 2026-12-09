import asyncio,uuid
from pathlib import Path
from p2_diseno import construir
async def main():
    Path('privado').mkdir(exist_ok=True)
    agent,c=await construir()
    try:
        r=await agent.ainvoke({'pregunta':'microbiome addiction graph','demo':True,'controles':True},{'configurable':{'thread_id':str(uuid.uuid4())}})
        print(r['status'],len(r['seleccion']),'pausa:',bool(r.get('__interrupt__')))
    finally: await c.close()
if __name__=='__main__':asyncio.run(main())
