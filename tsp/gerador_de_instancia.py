import os
import random

# Gera uma instancia sintetica no formato TSPLIB95 para testar escala.
# As instancias oficiais vem do site da Universidade de Heidelberg:
# https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/
# Elas trazem .opt.tour e por isso permitem medir gap; a sintetica NAO tem
# otimo conhecido, serve para medir TEMPO e comportamento em n grande.

DIR = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(DIR, 'tsps')

cidades = 300
lado = 1000          # coordenadas inteiras em [0, lado]
agrupamentos = 8     # 0 = espalhamento uniforme
semente = 7

nome = f'sintetica{cidades}'
random.seed(semente)

if agrupamentos > 0:
    # Cidades em nuvens: mapa uniforme e o caso FACIL do TSP euclidiano, porque
    # qualquer rota razoavel tem custo parecido. Agrupamento cria a decisao que
    # importa -- em que ordem visitar os grupos -- e e ai que as
    # meta-heuristicas se diferenciam do guloso.
    centros = [(random.uniform(0, lado), random.uniform(0, lado))
               for _ in range(agrupamentos)]
    raio = lado / (3.0 * agrupamentos)
    pontos = []
    for i in range(cidades):
        cx, cy = centros[i % agrupamentos]
        pontos.append((
            min(lado, max(0, int(random.gauss(cx, raio)))),
            min(lado, max(0, int(random.gauss(cy, raio)))),
        ))
else:
    pontos = [(random.randint(0, lado), random.randint(0, lado))
              for _ in range(cidades)]

os.makedirs(PASTA, exist_ok=True)
caminho = os.path.join(PASTA, f'{nome}.tsp')

with open(caminho, 'w') as arquivo:
    arquivo.write(f'NAME : {nome}\n')
    arquivo.write(f'COMMENT : instancia sintetica ({cidades} cidades, '
                  f'{agrupamentos} grupos, semente {semente})\n')
    arquivo.write('TYPE : TSP\n')
    arquivo.write(f'DIMENSION : {cidades}\n')
    arquivo.write('EDGE_WEIGHT_TYPE : EUC_2D\n')
    arquivo.write('NODE_COORD_SECTION\n')
    for i, (x, y) in enumerate(pontos, start=1):
        arquivo.write(f'{i} {x} {y}\n')
    arquivo.write('EOF\n')

print(f'Instancia gravada em {caminho}')