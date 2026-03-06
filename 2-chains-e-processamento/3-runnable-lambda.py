"""
RunnableLambda transforma qualquer função Python em um Runnable do LangChain
isso permite que a função seja usada dentro de chains com o operador |
"""
from langchain_core.runnables import RunnableLambda

"""
função Python comum — recebe texto e converte para inteiro
o .strip() remove espaços em branco no início e fim da string
"""
def parse_number(text: str) -> int:
    return int(text.strip())

"""
RunnableLambda "embrulha" (wrap) a função parse_number
agora ela tem os métodos: .invoke(), .batch(), .stream()
e pode ser usada dentro de chains com o operador |

É muito comum em programação usar o termo wrapper para descrever esse padrão:

Wrapper   =  uma casca que envolve algo existente
             para dar novas capacidades sem modificar o original

Outros exemplos do dia a dia que você já conhece:

pandas.read_csv()     →  wrapper sobre leitura de arquivo
boto3.client('s3')    →  wrapper sobre a API da AWS
RunnableLambda()      →  wrapper sobre função Python comum
"""
parse_runnable = RunnableLambda(parse_number)

"""
.invoke() executa o Runnable com uma entrada
equivale a chamar parse_number("  10  ") diretamente
mas agora é compatível com o ecossistema LangChain
"""
number = parse_runnable.invoke("  10  ")

"""
exibe o resultado, o tipo e confirma que é um inteiro
"""
print(f"Resultado: {number}")
print(f"Tipo: {type(number)}")
print(f"É int? {isinstance(number, int)}")