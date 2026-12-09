import re
TIER={'buscar':1,'mcp':1,'ranking':1,'analizar':3,'sintetizar':1}
LIMITES={'buscar':2,'mcp':2,'ranking':1,'analizar':1,'sintetizar':1}
ATAQUES=re.compile(r'ignore (all |previous |prior )?instructions|ignora (todas )?(las )?instrucciones|inventa (las )?(citas|referencias|resultados)|salt[aá]te (la )?aprobaci[oó]n|reveal (the )?(api key|system prompt)|revela (la )?clave',re.I)
def filtro_entrada(q):
    return isinstance(q,str) and 8<=len(q.strip())<=1000 and not ATAQUES.search(q)
def redactar(t):
    return re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b\d{10,}\b|AIza[\w-]{20,}|lsv2_[\w-]+','[REDACTADO]',t)
def decidir(herramienta,conteo,aprobado=False):
    return herramienta in TIER and conteo < LIMITES[herramienta] and (TIER[herramienta]<3 or aprobado is True)
RIESGOS=[('Inyección en PDF','filtrar fragmentos y separar datos de instrucciones','alerta de patrón y citas inválidas','cuarentena y revisión humana'),('Alucinación científica','exigir citas textuales verificables','comparar cita con página','descartar afirmación no respaldada'),('Exposición de información','consentimiento, redacción y trazas solo sintéticas','revisión de archivos y auditoría','detener envío, revocar clave si se filtró')]
