"""
Pipeline de sumarização Map-Reduce usando LCEL (LangChain Expression Language)
Fluxo completo:
  texto longo → divide em chunks → resume cada chunk (MAP) → resume tudo (REDUCE)
"""
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv
import os

"""
Carrega as variáveis do arquivo .env
MODEL_NAME: nome do modelo OpenAI a usar (ex: gpt-4o-mini)
OPENAI_API_KEY: chave de autenticação da OpenAI
"""
load_dotenv()

"""
Texto longo que será processado pelo pipeline
Na prática isso poderia vir de um PDF, banco de dados, S3, etc.
"""
long_text = """Dawn threads a pale gold through the alley of glass.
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
a endless song of ambition, struggle, and hope."""

"""
Divide o texto longo em pedaços menores (chunks)

chunk_size=300:    cada chunk tem no máximo 300 caracteres
chunk_overlap=50:  os últimos 50 caracteres do chunk anterior
                   aparecem no início do próximo chunk
                   isso preserva o contexto na fronteira entre chunks

exemplo visual:
  chunk1: "...ABC DEF GHI"
  chunk2: "GHI JKL MNO..."  ← "GHI" é o overlap do chunk1
"""
spliter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
parts = spliter.create_documents([long_text])

"""
Inicializa o modelo da OpenAI
model: lido do .env — sem hardcode no código
temperature=0: respostas determinísticas e precisas
               ideal para sumarização onde não queremos criatividade
"""
llm = ChatOpenAI(model=os.getenv("MODEL_NAME"), temperature=0)

"""
═══════════════════════════════════════════
ETAPA MAP — resume cada chunk individualmente
═══════════════════════════════════════════

map_prompt: template que instrui o modelo a resumir um único chunk
{context}: variável que será substituída pelo texto do chunk
"""
map_prompt = PromptTemplate.from_template(
    "Write a concise summary of the following text:\n{context}"
)

"""
map_chain: chain que processa UM chunk por vez
fluxo de um chunk:
  {"context": "texto do chunk"} → prompt montado → llm → string do resumo
"""
map_chain = map_prompt | llm | StrOutputParser()

"""
prepare_map_inputs: RunnableLambda que prepara a entrada para o map_chain

lambda docs: [{"context": d.page_content} for d in docs]
  ↑
  função anônima (lambda) que recebe a lista de Documents
  e transforma cada Document em um dicionário {"context": texto}
  porque o map_prompt espera um dicionário com a chave "context"

entrada:  [Document("texto1"), Document("texto2"), Document("texto3")]
saída:    [{"context": "texto1"}, {"context": "texto2"}, {"context": "texto3"}]

sem essa transformação o map_chain não saberia onde pegar o texto
de cada Document — ele precisa do dicionário {"context": ...}
"""
prepare_map_inputs = RunnableLambda(
    lambda docs: [{"context": d.page_content} for d in docs]
)

"""
map_stage: pipeline completo da etapa MAP

map_chain.map(): versão especial da chain que processa uma LISTA
                 em vez de chamar .invoke() um por um manualmente
                 processa todos os chunks em sequência automaticamente

fluxo do map_stage:
  [Document1, Document2, Document3]         ← entrada (parts)
          ↓ prepare_map_inputs (lambda)
  [{"context":"txt1"}, {"context":"txt2"}]  ← lista de dicionários
          ↓ map_chain.map()
  ["resumo1", "resumo2", "resumo3"]         ← lista de resumos
"""
map_stage = prepare_map_inputs | map_chain.map()

"""
═══════════════════════════════════════════
ETAPA REDUCE — consolida todos os resumos
═══════════════════════════════════════════

reduce_prompt: template que instrui o modelo a combinar todos os resumos
{context}: variável que será substituída por todos os resumos juntos
"""
reduce_prompt = PromptTemplate.from_template(
    "Combine the following summaries into a single concise summary:\n{context}"
)

"""
reduce_chain: chain que consolida todos os resumos em um único final
fluxo:
  {"context": "resumo1\nresumo2\nresumo3"} → prompt montado → llm → resumo final
"""
reduce_chain = reduce_prompt | llm | StrOutputParser()

"""
prepare_reduce_input: RunnableLambda que prepara a entrada para o reduce_chain

lambda summaries: {"context": "\n".join(summaries)}
  ↑
  função anônima (lambda) que recebe a lista de resumos parciais
  e os junta em uma única string separada por quebras de linha
  depois empacota no dicionário {"context": ...} que o reduce_prompt espera

entrada:  ["resumo1", "resumo2", "resumo3"]
saída:    {"context": "resumo1\nresumo2\nresumo3"}

"\n".join(summaries) = junta todos os resumos com quebra de linha entre eles
"""
prepare_reduce_input = RunnableLambda(
    lambda summaries: {"context": "\n".join(summaries)}
)

"""
pipeline: chain completa encadeando MAP e REDUCE com o operador |

fluxo completo do pipeline:

  parts (lista de Documents com os chunks do texto)
          ↓
  map_stage
    prepare_map_inputs (lambda): transforma Documents em dicionários
    map_chain.map(): resume cada chunk individualmente
          ↓
  lista de resumos parciais: ["resumo1", "resumo2", "resumo3"]
          ↓
  prepare_reduce_input (lambda): junta resumos em um único dicionário
          ↓
  reduce_chain: consolida tudo em um resumo final
          ↓
  string com o resumo final
"""
pipeline = map_stage | prepare_reduce_input | reduce_chain

"""
.invoke(parts): executa o pipeline completo passando a lista de chunks
result: string com o resumo final consolidado
"""
result = pipeline.invoke(parts)
print(result)








