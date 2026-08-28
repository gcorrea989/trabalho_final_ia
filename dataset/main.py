import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from dados import BaseCredito, PASTA_BASES, listar_bases
from modelos import Analista

DIR = os.path.dirname(os.path.abspath(__file__))

linha = '=' * 78

SEMENTE = 42
FRACAO_TESTE = 0.2

# Acima disso, ligar o ajuste de hiperparametros custa caro e o menu avisa.
AVISO_LINHAS_AJUSTE = 50000

AMOSTRAS_DISPONIVEIS = {
    '1': (20000, '20.000 linhas (rapido, para experimentar)'),
    '2': (50000, '50.000 linhas'),
    '3': (150000, '150.000 linhas'),
    '4': (None, 'Base inteira (pode nao caber na memoria)'),
}

# Qual valor de Y e o evento a detectar. Muda a leitura de precisao, recall e
# F1 -- que sao metricas de UMA classe. AUC e KS nao mudam.
EVENTOS_DISPONIVEIS = {
    '1': ('minoritaria', 'Classe minoritaria (automatico - o caso normal em credito)'),
    '2': (0, 'Y=0'),
    '3': (1, 'Y=1'),
}

# Quantas PARTICOES diferentes testar. Os modelos treinam de forma
# deterministica com a semente fixa, entao repetir sem mudar a particao daria o
# mesmo numero. O que varia e o sorteio treino/teste -- e e ele que decide se a
# diferenca entre dois modelos e real ou ruido.
REPETICOES_DISPONIVEIS = {
    '1': (1, '1 particao (rapido, mas nao mede a estabilidade)'),
    '2': (3, '3 particoes por modelo'),
    '3': (5, '5 particoes por modelo (conclusao mais defensavel)'),
}

AJUSTES_DISPONIVEIS = {
    '1': (False, 'Nao ajustar (usa o padrao da biblioteca)'),
    '2': (True, 'Ajustar hiperparametros (grade pequena na validacao)'),
}

# O limiar e a regra que transforma o score continuo em decisao "concede ou nao".
# Nao e propriedade do modelo: o mesmo modelo treinado, com limiar diferente,
# tem a mesma AUC e recall completamente diferentes.
LIMIARES_DISPONIVEIS = {
    '1': ('padrao', 'Fixo em 0.50 (o default, que supoe classes equilibradas)'),
    '2': ('f1', 'Escolhido na validacao para maximizar F1'),
    '3': ('custo', 'Escolhido na validacao para minimizar custo (FN vale 5x FP)'),
}


def escolher_base(diretorio=PASTA_BASES):
    """Menu de bases que ja devolve o objeto carregado e limpo.

    Carregar aqui permite tratar o erro sem derrubar o programa: base maior que
    o limite de memoria volta ao menu em vez de estourar traceback."""
    arquivos = listar_bases(diretorio)

    if not arquivos:
        print(f'Nenhum arquivo tabular encontrado em {diretorio}')
        return None

    print(f"""{linha}
Selecao da Base
{linha}""")
    for i, arquivo in enumerate(arquivos):
        print(f'{i + 1}. {arquivo}')
    print(linha)

    while True:
        escolha = input('Digite o numero da base (0 para sair): ')
        if escolha == '0':
            return None
        if not (escolha.isdigit() and 1 <= int(escolha) <= len(arquivos)):
            print('Opcao invalida!')
            continue

        caminho = os.path.join(diretorio, arquivos[int(escolha) - 1])
        amostra = escolher_opcao('Quantidade de Linhas', AMOSTRAS_DISPONIVEIS)
        evento = escolher_opcao('Classe a Detectar (evento)', EVENTOS_DISPONIVEIS)
        try:
            return BaseCredito(caminho, amostra=amostra, semente=SEMENTE,
                               evento=evento)
        except ValueError as erro:
            print(f'\nNao foi possivel usar esta base:\n  {erro}\nEscolha outra.\n')


def escolher_opcao(titulo, opcoes):
    """Menu generico: opcoes e um dict {chave: (valor_interno, rotulo)}."""
    print(f"""{linha}
{titulo}
{linha}""")
    for chave, (_, rotulo) in opcoes.items():
        print(f'{chave}. {rotulo}')
    print(linha)

    while True:
        escolha = input('Digite o numero da opcao: ')
        if escolha in opcoes:
            return opcoes[escolha][0]
        print('Opcao invalida!')


def imprimir_matriz(metricas, base=None, titulo='Matriz de confusao (teste)'):
    """Matriz de confusao em texto, com os quatro casos nomeados.

    Os rotulos vem da BASE, nao estao escritos no codigo. A primeira versao
    dizia "real 1 (mau)" na linha de baixo -- correto so quando o evento e o
    Y=1. Na base real o evento e o Y=0, e o rotulo fixo inverteria a leitura de
    qual erro e qual.
    """
    vn, fp, fn, vp = metricas['matriz']
    nao_evento = base.rotulo_nao_evento if base else 'nao-evento'
    evento = base.rotulo_evento if base else 'evento'
    largura = max(len(nao_evento), len(evento))
    print(f"""{titulo}
    {'':<{largura}}   previsto nao   previsto sim
    {nao_evento:<{largura}}   {vn:>12}   {fp:>12}   <- {fp} falsos positivos
    {evento:<{largura}}   {fn:>12}   {vp:>12}   <- {fn} eventos NAO detectados""")


def imprimir_ganhos(faixas, titulo='Tabela de ganhos por decil (teste)'):
    """Ordenamento em texto. A coluna que mais importa e o LIFT da faixa 1:
    quantas vezes mais eventos existem no topo do score do que na populacao."""
    if not faixas:
        return
    print(f'\n{titulo}')
    print(f'{"Faixa":>6}{"Linhas":>9}{"Eventos":>9}{"Taxa":>9}{"Lift":>8}'
          f'{"Captura":>10}{"Score min":>11}')
    print('-' * 62)
    for f in faixas:
        print(f'{f["faixa"]:>6}{f["linhas"]:>9}{f["eventos"]:>9}'
              f'{100 * f["taxa"]:>8.1f}%{f["lift"]:>8.2f}'
              f'{100 * f["captura"]:>9.1f}%{f["score_minimo"]:>11.4f}')


def relatorio_exec(nome, resultado, base, experimento=None, referencia=None):
    """Relatorio de um modelo. A metrica principal vem primeiro; a acuracia vem
    junto da referencia trivial, para nunca ser lida sozinha."""
    if resultado is None or resultado[0] is None:
        print(f'{nome}: nenhum modelo treinado')
        return False

    _modelo, metricas, tentativas, tempo = resultado
    vn, fp, fn, vp = metricas['matriz']
    positivos = fn + vp

    print(f"""{linha}
Resultados para {nome}:
- AUC-ROC (metrica principal): {metricas['auc']:.4f}
- KS: {metricas['ks']:.4f}
- Limiar de decisao: {metricas['limiar']:.2f}
- Precisao: {metricas['precisao']:.4f}  |  Recall: {metricas['recall']:.4f}  |  F1: {metricas['f1']:.4f}
- Acuracia: {metricas['acuracia']:.4f}{f" (referencia trivial: {referencia['acuracia']:.4f})" if referencia else ''}
- Custo dos erros ({fn} FN x5 + {fp} FP x1): {metricas['custo']:.0f}
- Configuracoes treinadas: {tentativas}
- Tempo total: {tempo:.2f}s""")

    if positivos:
        print(f'- Interpretacao: dos {positivos} casos positivos do teste, o '
              f'modelo identificou {vp} ({100 * metricas["recall"]:.1f}%)')

    if experimento:
        padrao = experimento['metricas_validacao_padrao']
        print(f'- Parametros escolhidos: {experimento["parametros"]}')
        if experimento['ajustado']:
            print(f'- AUC na validacao: {padrao["auc"]:.4f} sem ajuste -> '
                  f'{experimento["auc_validacao"]:.4f} depois do ajuste '
                  f'({experimento["tentativas"]} configuracoes)')

    print()
    imprimir_matriz(metricas, base=base)
    imprimir_ganhos(metricas.get('faixas'))

    if experimento and experimento.get('importancias'):
        print(f'\nAtributos mais influentes ({experimento["importancias_origem"]}):')
        for atributo, peso in experimento['importancias'][:10]:
            print(f'  {atributo:<40} {peso:.5f}')

    print(linha)
    return True


def executar(funcao, base, ajustar, limiar, importancias=True):
    """Chamada unica, com os mesmos argumentos para qualquer modelo."""
    return funcao(base, ajustar=ajustar, limiar=limiar, semente=SEMENTE,
                  importancias=importancias)


def resumir(nome, execucoes, experimento):
    """Agrega uma ou mais particoes num unico resumo.

    Media e desvio da AUC entram sempre, mesmo com uma particao (desvio zero),
    para o codigo ter um caminho so. Os detalhes que nao fazem media -- matriz,
    curva ROC, tabela de ganhos, importancias -- vem da PRIMEIRA particao, que e
    a unica reproduzivel por quem rodar de novo com a semente base.
    """
    aucs = [m['auc'] for m, _t, _s in execucoes]
    metricas, tentativas, _tempo = execucoes[0]
    return {
        'nome': nome,
        'auc': float(np.mean(aucs)),
        'auc_melhor': float(np.max(aucs)),
        'auc_desvio': float(np.std(aucs)),
        'execucoes': len(execucoes),
        'ks': float(np.mean([m['ks'] for m, _t, _s in execucoes])),
        'f1': float(np.mean([m['f1'] for m, _t, _s in execucoes])),
        'precisao': float(np.mean([m['precisao'] for m, _t, _s in execucoes])),
        'recall': float(np.mean([m['recall'] for m, _t, _s in execucoes])),
        'acuracia': float(np.mean([m['acuracia'] for m, _t, _s in execucoes])),
        'custo': float(np.mean([m['custo'] for m, _t, _s in execucoes])),
        'limiar': float(np.mean([m['limiar'] for m, _t, _s in execucoes])),
        'matriz': metricas['matriz'],
        'roc': metricas['roc'],
        'tentativas': tentativas,
        'tempo': float(np.mean([s for _m, _t, s in execucoes])),
        'faixas': metricas.get('faixas'),
        'parametros': experimento['parametros'] if experimento else '',
        'importancias': experimento['importancias'] if experimento else None,
        'importancias_origem': (experimento.get('importancias_origem')
                                if experimento else None),
    }


def imprimir_tabela(resumos, base, referencia=None):
    """Tabela comparativa, ordenada pela metrica principal."""
    print(f'\n{linha}')
    print(f'COMPARATIVO - {base.nome} | {base.n_linhas} linhas x '
          f'{base.n_colunas} atributos | {100 * base.taxa_positivos:.2f}% positivos')
    if referencia:
        print(f'Referencia trivial: acuracia {referencia["acuracia"]:.4f}, '
              f'AUC {referencia["auc"]:.4f}, recall {referencia["recall"]:.4f}, '
              f'F1 {referencia["f1"]:.4f}')
        print(f'Evento: {base.rotulo_evento} | precisao, recall e F1 se referem '
              f'a esta classe')
    print(linha)

    execucoes = resumos[0]['execucoes'] if resumos else 1
    print(f'{"Modelo":<22}{"AUC":>8}{"Desvio":>8}{"KS":>8}{"F1":>8}'
          f'{"Precisao":>10}{"Recall":>9}{"Acuracia":>10}{"Tempo(s)":>9}')
    print('-' * 87)
    for r in sorted(resumos, key=lambda x: x['auc'], reverse=True):
        print(f'{r["nome"]:<22}{r["auc"]:>8.4f}{r["auc_desvio"]:>8.4f}'
              f'{r["ks"]:>8.4f}{r["f1"]:>8.4f}{r["precisao"]:>10.4f}'
              f'{r["recall"]:>9.4f}{r["acuracia"]:>10.4f}{r["tempo"]:>9.2f}')
    print(f'(medias de {execucoes} particao(oes); desvio e da AUC entre elas)')
    print(linha)

    # Com mais de uma particao da para dizer se a disputa do topo e real: se a
    # distancia entre o primeiro e o segundo cabe dentro do desvio, os dois
    # empataram e escolher pelo primeiro decimal seria escolher ruido.
    if execucoes > 1 and len(resumos) > 1:
        ordenados = sorted(resumos, key=lambda x: x['auc'], reverse=True)
        distancia = ordenados[0]['auc'] - ordenados[1]['auc']
        margem = max(ordenados[0]['auc_desvio'], ordenados[1]['auc_desvio'])
        veredito = ('empate tecnico' if distancia < margem
                    else 'diferenca maior que a variacao entre particoes')
        print(f'{ordenados[0]["nome"]} x {ordenados[1]["nome"]}: '
              f'{distancia:+.4f} de AUC, desvio {margem:.4f} -> {veredito}')
        print(linha)

    vencedor = max(resumos, key=lambda x: x['auc'])
    print(f'\nMELHOR PIPELINE: {vencedor["nome"]}')
    print(f'  Parametros: {vencedor["parametros"]}')
    print(f'  Limiar: {vencedor["limiar"]:.2f} | AUC {vencedor["auc"]:.4f} | '
          f'KS {vencedor["ks"]:.4f} | F1 {vencedor["f1"]:.4f}')
    imprimir_matriz({'matriz': vencedor['matriz']}, base=base,
                    titulo='  Matriz de confusao do vencedor:')

    imprimir_ganhos(vencedor['faixas'],
                    titulo='  Tabela de ganhos do vencedor (teste):')

    if vencedor['importancias']:
        print(f'\n  Atributos mais influentes '
              f'({vencedor["importancias_origem"]}):')
        for atributo, peso in vencedor['importancias'][:10]:
            print(f'    {atributo:<40} {peso:.5f}')
    print(linha)


def exportar_csv(resumos, base, contexto):
    nome_arquivo = os.path.join(DIR, f'resultados_{base.nome}.csv')
    with open(nome_arquivo, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f, delimiter=';')
        escritor.writerow(['base', 'linhas', 'atributos', 'taxa_positivos',
                           'ajuste', 'modo_limiar', 'modelo', 'particoes',
                           'auc', 'auc_melhor', 'auc_desvio', 'ks', 'f1',
                           'precisao', 'recall', 'acuracia', 'limiar',
                           'vn', 'fp', 'fn', 'vp', 'custo', 'configuracoes',
                           'tempo_s', 'parametros'])
        for r in sorted(resumos, key=lambda x: x['auc'], reverse=True):
            vn, fp, fn, vp = r['matriz']
            escritor.writerow([
                base.nome, base.n_linhas, base.n_colunas,
                f'{base.taxa_positivos:.4f}',
                'sim' if contexto['ajustar'] else 'nao', contexto['limiar'],
                r['nome'], r['execucoes'], f'{r["auc"]:.4f}',
                f'{r["auc_melhor"]:.4f}', f'{r["auc_desvio"]:.4f}',
                f'{r["ks"]:.4f}', f'{r["f1"]:.4f}',
                f'{r["precisao"]:.4f}', f'{r["recall"]:.4f}',
                f'{r["acuracia"]:.4f}', f'{r["limiar"]:.2f}',
                vn, fp, fn, vp, f'{r["custo"]:.0f}', r['tentativas'],
                f'{r["tempo"]:.2f}', r['parametros'],
            ])
    print(f'Tabela exportada para {nome_arquivo}')

    # Segundo arquivo com a tabela de ganhos do vencedor: e a evidencia que vai
    # para o slide, e transcrever dez linhas do terminal na mao e onde erro de
    # digitacao aparece.
    vencedor = max(resumos, key=lambda x: x['auc'])
    if vencedor.get('faixas'):
        arquivo_faixas = os.path.join(DIR, f'ganhos_{base.nome}.csv')
        with open(arquivo_faixas, 'w', newline='', encoding='utf-8') as f:
            escritor = csv.writer(f, delimiter=';')
            escritor.writerow(['modelo', 'faixa', 'linhas', 'eventos', 'taxa',
                               'lift', 'captura_acumulada', 'score_minimo'])
            for faixa in vencedor['faixas']:
                escritor.writerow([
                    vencedor['nome'], faixa['faixa'], faixa['linhas'],
                    faixa['eventos'], f'{faixa["taxa"]:.4f}',
                    f'{faixa["lift"]:.4f}', f'{faixa["captura"]:.4f}',
                    f'{faixa["score_minimo"]:.6f}',
                ])
        print(f'Tabela de ganhos exportada para {arquivo_faixas}')


# ======================================================================
# GRAFICOS
# ======================================================================
CORES = {
    'Regressao Logistica': '#1F77B4',
    'Arvore de Decisao': '#FF7F0E',
    'Random Forest': '#2CA02C',
    'Gradient Boosting': '#9467BD',
}
COR_REFERENCIA = '#8C8C8C'


def cor_de(nome):
    return CORES.get(nome, '#666666')


def gerar_grafico_comparativo(resumos, base, contexto, referencia=None):
    """Tres paineis: ordenacao, decisao e custo computacional.

    Separados porque medem coisas diferentes. AUC e KS nao dependem de limiar -- 
    medem se o modelo ORDENA bem. Precisao e recall dependem, e medem a DECISAO
    tomada. Misturar os dois grupos no mesmo painel sugere que sao a mesma
    escala de qualidade, e nao sao.
    """
    if not resumos:
        print('Nenhum resultado para plotar.')
        return

    resumos = sorted(resumos, key=lambda x: x['auc'], reverse=True)
    nomes = [r['nome'] for r in resumos]
    cores = [cor_de(n) for n in nomes]
    posicoes = np.arange(len(nomes))

    fig, eixos = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle(
        f'{base.nome} | {base.n_linhas} linhas x {base.n_colunas} atributos | '
        f'{100 * base.taxa_positivos:.1f}% positivos | ajuste: '
        f'{"sim" if contexto["ajustar"] else "nao"} | limiar: {contexto["limiar"]}',
        fontsize=12)

    # --- painel 1: capacidade de ordenar (independe do limiar) ---
    eixo = eixos[0]
    eixo.bar(posicoes - 0.2, [r['auc'] for r in resumos], width=0.4,
             color=cores, label='AUC')
    eixo.bar(posicoes + 0.2, [r['ks'] for r in resumos], width=0.4,
             color=cores, alpha=.55, label='KS')
    eixo.axhline(0.5, color=COR_REFERENCIA, linestyle='--', linewidth=1.2)
    eixo.annotate('AUC 0.5 = sorteio', xy=(len(nomes) - 0.5, 0.51),
                  ha='right', fontsize=8, color=COR_REFERENCIA)
    eixo.set_title('Ordenacao: AUC (solido) e KS (claro)')
    eixo.set_ylim(0, 1.05)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels(nomes, rotation=20, ha='right', fontsize=8)
    for i, r in enumerate(resumos):
        eixo.annotate(f'{r["auc"]:.3f}', xy=(i - 0.2, r['auc']), xytext=(0, 4),
                      textcoords='offset points', ha='center', fontsize=8)

    # --- painel 2: decisao no limiar escolhido ---
    eixo = eixos[1]
    eixo.bar(posicoes - 0.2, [r['precisao'] for r in resumos], width=0.4,
             color=cores, label='Precisao')
    eixo.bar(posicoes + 0.2, [r['recall'] for r in resumos], width=0.4,
             color=cores, alpha=.55, label='Recall')
    if referencia:
        eixo.axhline(referencia['recall'], color=COR_REFERENCIA, linestyle=':',
                     linewidth=1.6)
    eixo.set_title('Decisao: precisao (solido) e recall (claro)')
    eixo.set_ylim(0, 1.05)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels([f'{r["nome"]}\nlimiar {r["limiar"]:.2f}'
                          for r in resumos], rotation=20, ha='right', fontsize=8)
    for i, r in enumerate(resumos):
        eixo.annotate(f'{r["recall"]:.2f}', xy=(i + 0.2, r['recall']),
                      xytext=(0, 4), textcoords='offset points', ha='center',
                      fontsize=8)

    # --- painel 3: tempo ---
    eixo = eixos[2]
    eixo.bar(nomes, [r['tempo'] for r in resumos], color=cores)
    eixo.set_title('Tempo de treino + ajuste')
    eixo.set_ylabel('Segundos')
    eixo.margins(y=0.15)
    eixo.set_xticks(posicoes)
    eixo.set_xticklabels(nomes, rotation=20, ha='right', fontsize=8)
    for i, r in enumerate(resumos):
        eixo.annotate(f'{r["tempo"]:.1f}s ({r["tentativas"]}x)',
                      xy=(i, r['tempo']), xytext=(0, 4),
                      textcoords='offset points', ha='center', fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.show()


def gerar_grafico_roc(resumos, base):
    """Curvas ROC sobrepostas.

    A diagonal e o sorteio. A distancia vertical maxima entre a curva e a
    diagonal e exatamente o KS, o que torna as duas metricas a mesma figura
    lida de dois jeitos.
    """
    if not resumos:
        return

    plt.figure(figsize=(8, 8))
    plt.title(f'Curvas ROC - {base.nome}', fontsize=13)
    for r in sorted(resumos, key=lambda x: x['auc'], reverse=True):
        fp, vp = r['roc']
        plt.plot(fp, vp, color=cor_de(r['nome']), linewidth=1.8,
                 label=f'{r["nome"]} (AUC {r["auc"]:.3f}, KS {r["ks"]:.3f})')
    plt.plot([0, 1], [0, 1], color=COR_REFERENCIA, linestyle='--',
             linewidth=1.2, label='Sorteio (AUC 0.500)')
    plt.xlabel('Falsos positivos (bons recusados)')
    plt.ylabel('Verdadeiros positivos (maus detectados)')
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.show()


def gerar_grafico_ganhos(resumo, base):
    """Taxa de evento por faixa (barras) e captura acumulada (linha).

    Dois eixos porque sao duas perguntas diferentes com a mesma origem: as
    barras respondem "o risco esta concentrado no topo?" e a linha responde
    "quanto do problema eu pego se olhar apenas as N primeiras faixas?". A
    diagonal cinza e o que a linha faria num modelo sem poder de ordenacao.
    """
    faixas = resumo.get('faixas')
    if not faixas:
        return

    numeros = [f['faixa'] for f in faixas]
    taxas = [100 * f['taxa'] for f in faixas]
    capturas = [100 * f['captura'] for f in faixas]
    taxa_geral = 100 * base.taxa_positivos

    fig, eixo = plt.subplots(figsize=(11, 6))
    fig.suptitle(f'Ganhos por decil - {resumo["nome"]} | {base.nome}', fontsize=12)

    eixo.bar(numeros, taxas, color=cor_de(resumo['nome']), alpha=.85,
             label='Taxa de evento na faixa')
    eixo.axhline(taxa_geral, color=COR_REFERENCIA, linestyle='--', linewidth=1.4,
                 label=f'Taxa geral ({taxa_geral:.1f}%)')
    eixo.set_xlabel('Faixa de score (1 = scores mais altos)')
    eixo.set_ylabel('Taxa de evento (%)')
    eixo.set_xticks(numeros)
    # teto fixo em 105: taxa e percentual, e deixar a margem automatica
    # esticar o eixo ate 110% sugere que existe taxa acima de 100
    eixo.set_ylim(0, 105)
    for f, taxa in zip(faixas, taxas):
        eixo.annotate(f'{f["lift"]:.2f}x', xy=(f['faixa'], taxa), xytext=(0, 4),
                      textcoords='offset points', ha='center', fontsize=8)

    direito = eixo.twinx()
    direito.plot(numeros, capturas, color='#111111', marker='o', linewidth=1.8,
                 label='Captura acumulada')
    direito.plot(numeros, [100 * n / len(numeros) for n in numeros],
                 color=COR_REFERENCIA, linestyle=':', linewidth=1.4,
                 label='Sem ordenacao (diagonal)')
    direito.set_ylabel('Eventos capturados acumulados (%)')
    direito.set_ylim(0, 105)

    # legenda ABAIXO da area de plotagem: no canto superior direito ela cobria
    # justamente o trecho onde a curva de captura satura, que e o que se quer ler
    manipuladores = (eixo.get_legend_handles_labels()[0]
                     + direito.get_legend_handles_labels()[0])
    rotulos = (eixo.get_legend_handles_labels()[1]
               + direito.get_legend_handles_labels()[1])
    fig.legend(manipuladores, rotulos, loc='lower center', ncol=4, fontsize=9,
               frameon=False)

    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.show()


def gerar_grafico_vencedor(resumo, base):
    """Matriz de confusao e atributos mais influentes do modelo vencedor."""
    tem_importancias = bool(resumo['importancias'])
    colunas = 2 if tem_importancias else 1
    fig, eixos = plt.subplots(1, colunas, figsize=(7 * colunas, 6))
    eixos = np.atleast_1d(eixos)
    fig.suptitle(f'Melhor pipeline: {resumo["nome"]} | limiar '
                 f'{resumo["limiar"]:.2f} | AUC {resumo["auc"]:.3f}', fontsize=12)

    vn, fp, fn, vp = resumo['matriz']
    matriz = np.array([[vn, fp], [fn, vp]], dtype=float)

    eixo = eixos[0]
    # normaliza POR LINHA: o que interessa e "de cada 100 maus, quantos peguei",
    # e nao a contagem crua, que numa base desbalanceada e dominada pela classe
    # majoritaria e faz a celula dos acertos da minoria desaparecer
    proporcoes = matriz / matriz.sum(axis=1, keepdims=True)
    eixo.imshow(proporcoes, cmap='Blues', vmin=0, vmax=1)
    eixo.set_xticks([0, 1], ['previsto nao', 'previsto sim'])
    eixo.set_yticks([0, 1], [base.rotulo_nao_evento, base.rotulo_evento])
    eixo.set_title('Matriz de confusao (cor = % da linha)')
    for i in range(2):
        for j in range(2):
            eixo.annotate(f'{int(matriz[i, j])}\n{100 * proporcoes[i, j]:.1f}%',
                          xy=(j, i), ha='center', va='center', fontsize=13,
                          color='white' if proporcoes[i, j] > 0.5 else 'black')

    if tem_importancias:
        eixo = eixos[1]
        atributos = [a for a, _ in resumo['importancias']][::-1]
        pesos = [p for _, p in resumo['importancias']][::-1]
        eixo.barh(atributos, pesos, color=cor_de(resumo['nome']))
        eixo.set_title(f'15 atributos mais influentes\n'
                       f'({resumo["importancias_origem"]})', fontsize=10)
        eixo.tick_params(axis='y', labelsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


# ======================================================================
# PROGRAMA
# ======================================================================

if __name__ == '__main__':
    print(f"Concessao de Credito - Aprendizado Supervisionado {'=' * 25}")

    base = escolher_base()
    if base is None:
        print('Nenhuma base carregada. Encerrando.')
        exit()

    base.resumo()
    base.preparar_divisao(fracao_teste=FRACAO_TESTE)

    mais_faltantes = base.colunas_mais_faltantes(5)
    if len(mais_faltantes):
        print('Colunas com mais ausencia (apos converter as sentinelas):')
        for coluna, taxa in mais_faltantes.items():
            print(f'  {coluna:<30} {100 * taxa:.1f}%')

    analista = Analista()
    referencia = analista.referencia_trivial(base)
    print(f'\nReferencia trivial (responde sempre a classe majoritaria): '
          f'acuracia {referencia["acuracia"]:.4f}, AUC {referencia["auc"]:.4f}, '
          f'recall {referencia["recall"]:.4f}, F1 {referencia["f1"]:.4f}')

    MODELOS_BASE = {
        '1': ('Regressao Logistica', analista.logistica_alg),
        '2': ('Arvore de Decisao', analista.arvore_alg),
        '3': ('Random Forest', analista.floresta_alg),
        '4': ('Gradient Boosting', analista.boosting_alg),
    }

    ultimos_resumos = []
    ultimo_contexto = {}

    while True:
        print('\nMenu - Escolha o modelo que deseja testar')
        print(linha)
        print("""1 - Regressao Logistica
2 - Arvore de Decisao
3 - Random Forest
4 - Gradient Boosting
8 - Todos (comparativo, tabela e graficos)
9 - Exportar o ultimo comparativo em CSV
0 - Sair
        """)

        escolha = input('Digite o numero de sua escolha: ')

        if escolha == '0':
            print('Encerrando...')
            break

        elif escolha in MODELOS_BASE:
            nome, funcao = MODELOS_BASE[escolha]
            ajustar = escolher_opcao('Ajuste de Hiperparametros', AJUSTES_DISPONIVEIS)
            limiar = escolher_opcao('Limiar de Decisao', LIMIARES_DISPONIVEIS)

            print(f'\nTreinando {nome}...')
            resultado = executar(funcao, base, ajustar, limiar)
            experimento = analista.ultimo_experimento
            _modelo, metricas, tentativas, tempo = resultado

            if relatorio_exec(nome, resultado, base, experimento=experimento,
                              referencia=referencia):
                resumo = resumir(nome, [(metricas, tentativas, tempo)], experimento)
                gerar_grafico_roc([resumo], base)
                gerar_grafico_ganhos(resumo, base)
                gerar_grafico_vencedor(resumo, base)

        elif escolha == '8':
            ajustar = escolher_opcao('Ajuste de Hiperparametros (para todos)',
                                     AJUSTES_DISPONIVEIS)
            if ajustar and base.n_linhas > AVISO_LINHAS_AJUSTE:
                # Cada combinacao da grade e um treino completo. Medido em
                # 12 mil linhas: o boosting com 8 combinacoes levou 73s e a
                # floresta com 4 levou 40s. Em 150 mil linhas isso vira dezenas
                # de minutos, e o aviso evita a surpresa no meio da gravacao.
                print(f'\nAviso: ajuste ligado em {base.n_linhas} linhas. Cada '
                      f'combinacao da grade e um treino completo -- os quatro '
                      f'modelos juntos podem levar dezenas de minutos.')
            limiar = escolher_opcao('Limiar de Decisao (para todos)',
                                    LIMIARES_DISPONIVEIS)
            repeticoes = escolher_opcao('Particoes por Modelo',
                                        REPETICOES_DISPONIVEIS)
            contexto = {'ajustar': ajustar, 'limiar': limiar,
                        'repeticoes': repeticoes}

            resumos = []
            for chave in sorted(MODELOS_BASE):
                nome, funcao = MODELOS_BASE[chave]
                print(f'\nTreinando {nome} ({repeticoes} particao(oes))...')

                execucoes, experimento = [], None
                for r in range(repeticoes):
                    # reparte a base antes de cada rodada; a particao r=0 usa a
                    # semente base, entao a primeira e sempre reproduzivel
                    base.preparar_divisao(fracao_teste=FRACAO_TESTE,
                                          semente=SEMENTE + r, silencioso=True)
                    resultado = executar(funcao, base, ajustar, limiar,
                                         importancias=(r == 0))
                    _m, metricas, tentativas, tempo = resultado
                    execucoes.append((metricas, tentativas, tempo))
                    if r == 0:
                        experimento = analista.ultimo_experimento
                    print(f'  particao {r + 1}: AUC {metricas["auc"]:.4f} | '
                          f'KS {metricas["ks"]:.4f} | F1 {metricas["f1"]:.4f} | '
                          f'{tentativas} configuracoes | {tempo:.2f}s')

                resumos.append(resumir(nome, execucoes, experimento))

            # deixa a base na particao base, para a opcao 9 e novas execucoes
            # individuais nao herdarem a ultima particao da repeticao
            base.preparar_divisao(fracao_teste=FRACAO_TESTE, semente=SEMENTE,
                                  silencioso=True)

            imprimir_tabela(resumos, base, referencia=referencia)
            ultimos_resumos = resumos
            ultimo_contexto = contexto

            vencedor = max(resumos, key=lambda x: x['auc'])
            gerar_grafico_comparativo(resumos, base, contexto, referencia=referencia)
            gerar_grafico_roc(resumos, base)
            gerar_grafico_ganhos(vencedor, base)
            gerar_grafico_vencedor(vencedor, base)

        elif escolha == '9':
            if not ultimos_resumos:
                print('Rode a opcao 8 antes de exportar.')
            else:
                exportar_csv(ultimos_resumos, base, ultimo_contexto)

        else:
            print('Escolha invalida.')