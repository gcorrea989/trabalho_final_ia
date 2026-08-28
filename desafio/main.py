import os
import matplotlib.pyplot as plt
from icecream import ic

from mapa import Labirinto
from algoritmos import Teseu

DIR = os.path.dirname(os.path.abspath(__file__))

linha = '=' * 70

MOVIMENTOS_DISPONIVEIS = {
    '1': ('direcionado', 'Direcionado automático (prioriza o sentido real do alvo)'),
    '2': ('horario', 'Sentido horário (8 direções)'),
    '3': ('antihorario', 'Sentido anti-horário (8 direções)'),
    '4': ('quatro_direcoes', 'Apenas ortogonais (4 direções / Manhattan)'),
}

DISTANCIAS_DISPONIVEIS = {
    '1': (None, 'Nenhuma (ordem fixa da lista de movimentos)'),
    '2': ('manhattan', 'Manhattan'),
    '3': ('euclidiana', 'Euclidiana'),
    '4': ('chebyshev', 'Chebyshev'),
    '5': ('octile', 'Octile'),
    '6': ('minkowski', 'Minkowski (ordem p definida na classe Teseu)'),
}


def escolher_mapa(diretorio):
    arquivos_mapa = [f for f in os.listdir(diretorio) if f.endswith('.txt')]

    if not arquivos_mapa:
        print('Nenhum arquivo com mapa encontrado.')
        return None

    print(f"""{linha}
Seleção de Mapa
{linha}""")
    for i, arquivo in enumerate(arquivos_mapa):
        print(f'{i + 1}. {arquivo}')

    print(f'{linha}')

    while True:
        escolha = input(f'Digite o número do Mapa:')
        if escolha.isdigit() and 1 <= int(escolha) <= len(arquivos_mapa):
            mapa_escolhido = arquivos_mapa[int(escolha) - 1]
            print('Carregando mapa...')
            return os.path.join(diretorio, mapa_escolhido)
        else:
            print('Opção inválida!')


def escolher_opcao(titulo, opcoes):
    """Menu genérico: opcoes é um dict {chave: (valor_interno, rotulo)}."""
    print(f"""{linha}
{titulo}
{linha}""")
    for chave, (_, rotulo) in opcoes.items():
        print(f'{chave}. {rotulo}')
    print(linha)

    while True:
        escolha = input('Digite o número da opção: ')
        if escolha in opcoes:
            return opcoes[escolha][0]
        print('Opção inválida!')


def relatorio_exec(algoritmo, resultado):
    if resultado is None or resultado[0] is None:
        print(f'{algoritmo}: Nenhum caminho encontrado')
        ic(resultado)
        return False

    caminho, iteracoes, casas_visitadas, tempo = resultado
    passos = len(caminho) - 1

    print(f"""{linha}
Resultados para {algoritmo}:
- Tempo de execução: {tempo}
- Qtd. Iterações/Laços: {iteracoes}
- Casas Analisadas: {casas_visitadas}
- Passos: {passos}
{linha}""")
    return True


def gerar_grafico_comparativo(dados, tipo_movimento, tipo_distancia):
    """Gera um gráfico de barras com 3 subplots (iterações, casas analisadas
    e passos), um por algoritmo. Subplots separados porque as escalas dessas
    métricas costumam ser bem diferentes entre si (ex: iterações na casa das
    centenas vs. passos na casa das dezenas)."""
    if not dados:
        print('Nenhum resultado válido para gerar gráfico (nenhum algoritmo encontrou caminho).')
        return

    nomes = [d['nome'] for d in dados]
    iteracoes = [d['iteracoes'] for d in dados]
    visitados = [d['visitados'] for d in dados]
    passos = [d['passos'] for d in dados]

    fig, eixos = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle(
        f'Comparativo entre Algoritmos — movimento: {tipo_movimento} / distância: {tipo_distancia or "nenhuma"}',
        fontsize=13
    )

    metricas = [
        ('Iterações/Laços', iteracoes, 'steelblue'),
        ('Casas Analisadas', visitados, 'darkorange'),
        ('Passos no Caminho', passos, 'seagreen'),
    ]

    for eixo, (titulo, valores, cor) in zip(eixos, metricas):
        barras = eixo.bar(nomes, valores, color=cor)
        eixo.set_title(titulo)
        eixo.set_ylabel(titulo)
        eixo.tick_params(axis='x', rotation=20)

        for barra in barras:
            altura = barra.get_height()
            eixo.annotate(
                f'{altura:.0f}',
                xy=(barra.get_x() + barra.get_width() / 2, altura),
                xytext=(0, 3),
                textcoords='offset points',
                ha='center',
                fontsize=9
            )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


if __name__ == '__main__':
    print(f"Desafio do Labirinto {'=' * 50}")
    caminho_mapa = escolher_mapa(DIR)

    if not caminho_mapa:
        print("Arquivo de Mapa não reconhecido.")
        exit()

    mapa = Labirinto(caminho_mapa)
    # print('Teste:')
    # print(f'Valor do ponto de partida: {mapa.matriz[0][0]}')
    # print(f'Posição do alvo: {mapa.alvo}')
    solver = Teseu()

    ALGORITMOS_BASE = {
        '1': ('BFS', solver.bfs_alg),
        '2': ('DFS', solver.dfs_alg),
        '3': ('Dijkstra', solver.dijkstra_alg),
        '4': ('A*', solver.astar_alg),
        '5': ('Bidirecional', solver.bidirecional_alg),
    }

    while True:
        print('Menu - Escolha o Algoritmo que deseja testar')
        print(f"{linha}")
        print("""1 - BFS
2 - DFS
3 - Dijkstra
4 - A*
5 - Bidirecional (menor nº de iterações)
8 - Todos (relatório comparativo, com as mesmas opções de movimento/distância)
0 - Sair
        """)

        escolha = input("Digite o número de sua escolha: ")

        if escolha == '0':
            print('Encerrando...')
            break

        elif escolha in ALGORITMOS_BASE:
            nome, funcao = ALGORITMOS_BASE[escolha]

            tipo_movimento = escolher_opcao('Tipo de Movimento', MOVIMENTOS_DISPONIVEIS)
            tipo_distancia = escolher_opcao('Fórmula de Distância / Heurística', DISTANCIAS_DISPONIVEIS)

            # A* exige heurística; com custo unitário a exata é chebyshev
            if nome == 'A*' and tipo_distancia is None:
                tipo_distancia = solver.HEURISTICA_EXATA
                print(f'A* precisa de uma heurística. Usando "{tipo_distancia}" por padrão.')
            # O bidirecional também precisa de heurística. A euclidiana é a que
            # rendeu menos loops neste mapa (ver comentário em bidirecional_alg).
            if nome == 'Bidirecional' and tipo_distancia is None:
                tipo_distancia = 'euclidiana'
                print(f'Bidirecional precisa de uma heurística. Usando "{tipo_distancia}" por padrão.')

            nome_completo = f'{nome} [{tipo_movimento} / dist={tipo_distancia or "nenhuma"}]'
            res = funcao(mapa, tipo_movimento=tipo_movimento, tipo_distancia=tipo_distancia)

            if relatorio_exec(nome_completo, res):
                # a exploração é lida do solver, não da tupla de retorno:
                # assim os cinco algoritmos mantêm a mesma assinatura
                mapa.exibir_labirinto(caminho=res[0], algoritmo=nome_completo,
                                      exploracao=solver.ultima_exploracao)

        elif escolha == '8':
            tipo_movimento = escolher_opcao('Tipo de Movimento (aplicado a todos)', MOVIMENTOS_DISPONIVEIS)
            tipo_distancia = escolher_opcao('Fórmula de Distância / Heurística (aplicada a todos)', DISTANCIAS_DISPONIVEIS)
            tipo_distancia_astar = tipo_distancia or solver.HEURISTICA_EXATA

            dados_grafico = []
            for chave, (nome, funcao) in ALGORITMOS_BASE.items():
                if nome == 'A*':
                    dist_usada = tipo_distancia_astar
                elif nome == 'Bidirecional':
                    dist_usada = tipo_distancia or 'euclidiana'
                else:
                    dist_usada = tipo_distancia
                nome_completo = f'{nome} [{tipo_movimento} / dist={dist_usada or "nenhuma"}]'
                res = funcao(mapa, tipo_movimento=tipo_movimento, tipo_distancia=dist_usada)

                if relatorio_exec(nome_completo, res):
                    caminho, iteracoes, casas_visitadas, tempo = res
                    dados_grafico.append({
                        'nome': nome,  # nome curto (BFS, DFS, ...) pra não poluir o eixo x
                        'iteracoes': iteracoes,
                        'visitados': casas_visitadas,
                        'passos': len(caminho) - 1,
                    })

            gerar_grafico_comparativo(dados_grafico, tipo_movimento, tipo_distancia)

        else:
            print('Escolha inválida.')