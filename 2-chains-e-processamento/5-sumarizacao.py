"""
Importações atualizadas para LangChain 1.x
load_summarize_chain foi removido — substituído por chain moderna com LCEL
"""
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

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
chunk_overlap=70: os últimos 70 caracteres do chunk anterior
                  aparecem no início do próximo — preserva contexto
"""
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=70,
)

parts = splitter.create_documents([long_text])

"""
Template de sumarização
recebe cada chunk e pede um resumo conciso
"""
summary_prompt = PromptTemplate(
    input_variables=["text"],
    template="""Write a concise summary of the following text:
    
{text}

CONCISE SUMMARY:"""
)

"""
Modelo da OpenAI com temperatura 0
temperatura 0 = respostas determinísticas, precisas
"""
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

"""
Chain de sumarização usando LCEL (forma moderna do LangChain 1.x)
substitui o load_summarize_chain removido na versão 1.x

fluxo:
chunk de texto → prompt montado → llm → string do resumo
"""
chain_summarize = summary_prompt | llm | StrOutputParser()

"""
Sumariza cada chunk individualmente
e junta todos os resumos em um texto único
"""
summaries = []
for part in parts:
    summary = chain_summarize.invoke({"text": part.page_content})
    summaries.append(summary)

"""
Faz um resumo final de todos os resumos parciais
consolida tudo em uma resposta única
"""
final_prompt = PromptTemplate(
    input_variables=["text"],
    template="""You have the following summaries of different parts of a text.
Write a single cohesive final summary:

{text}

FINAL SUMMARY:"""
)

final_chain = final_prompt | llm | StrOutputParser()

all_summaries = "\n".join(summaries)
result = final_chain.invoke({"text": all_summaries})

print(result)