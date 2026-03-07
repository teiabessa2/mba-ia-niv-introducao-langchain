"""
Importações atualizadas para LangChain 1.x
VERBOSE lido do .env — controla se mostra ou não o processo
VERBOSE=true  → mostra cada chunk e resumo parcial (modo debug)
VERBOSE=false → mostra só o resultado final (modo produção)
"""
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

"""
Lê as variáveis do .env
MODEL_NAME: modelo da OpenAI a usar
VERBOSE: se True mostra o processo, se False mostra só o resultado
"""
MODEL_NAME = os.getenv("MODEL_NAME")
VERBOSE = False

long_text = """
Dawn threads a pale gold through the alley of glass.
The city yawns in a chorus of brakes and distant sirens.
Windows blink awake, one by one, like sleepy eyes.
Streetcloth of steam curls from manholes, a quiet river.
Coffee steam spirals above a newspaper's pale print.
Pedestrians sketch light on sidewalks, hurried, loud with umbrellas.
Buses swallow the morning with their loud yawns.
A sparrow perches on a steel beam, surveying the grid.
The subway sighs somewhere underground, a heartbeat rising.
Neon still glows in the corners where night refused to retire.
A cyclist cuts through the chorus, bright with chrome and momentum.
The city clears its throat, the air turning a little less electric.
Shoes hiss on concrete, a thousand small verbs of arriving.
Dawn keeps its promises in the quiet rhythm of a waking metropolis.
The morning light cascades through towering windows of steel and glass,
casting geometric shadows on busy streets below.
Traffic flows like rivers of metal and light,
while pedestrians weave through crosswalks with purpose.
Coffee shops exhale warmth and the aroma of fresh bread,
as commuters clutch their cups like talismans against the cold.
Street vendors call out in a symphony of languages,
their voices mixing with the distant hum of construction.
Pigeons dance between the feet of hurried workers,
finding crumbs of breakfast pastries on concrete sidewalks.
The city breathes in rhythm with a million heartbeats,
each person carrying dreams and deadlines in equal measure.
Skyscrapers reach toward clouds that drift like cotton,
while far below, subway trains rumble through tunnels.
This urban orchestra plays from dawn until dusk,
a endless song of ambition, struggle, and hope.
"""

"""
Divide o texto em chunks menores
chunk_size=250: cada pedaço tem no máximo 250 caracteres
chunk_overlap=70: preserva contexto entre chunks
"""
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=70,
)

parts = splitter.create_documents([long_text])

"""
Template MAP — resume cada chunk individualmente
"""
map_prompt = PromptTemplate(
    input_variables=["text"],
    template="""Write a concise summary of the following text:

{text}

CONCISE SUMMARY:"""
)

"""
Template REDUCE — consolida todos os resumos em um final
"""
reduce_prompt = PromptTemplate(
    input_variables=["text"],
    template="""You have summaries of different parts of a text.
Write a single cohesive final summary:

{text}

FINAL SUMMARY:"""
)

"""
Modelo lido do .env
temperatura 0 = respostas determinísticas e precisas
"""
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

"""
ETAPA MAP — resume cada chunk individualmente
se VERBOSE=true mostra cada chunk e seu resumo
se VERBOSE=false processa silenciosamente
"""
map_chain = map_prompt | llm | StrOutputParser()

if VERBOSE:
    print("=== ETAPA MAP — resumindo cada chunk ===")

summaries = []
for i, part in enumerate(parts):
    summary = map_chain.invoke({"text": part.page_content})
    summaries.append(summary)

    if VERBOSE:
        print(f"\nChunk {i+1}:")
        print(part.page_content)
        print("-" * 30)
        print(f"Resumo: {summary}")

"""
ETAPA REDUCE — consolida todos os resumos em um final
"""
reduce_chain = reduce_prompt | llm | StrOutputParser()

all_summaries = "\n".join(summaries)

if VERBOSE:
    print("\n=== ETAPA REDUCE — resumo final ===")

result = reduce_chain.invoke({"text": all_summaries})
print(result)