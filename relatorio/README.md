# Relatório

Pasta de trabalho do relatório final (entrega de 07/12/2026). Fica no repositório para o grupo todo ver e comentar, mas **não entra no zip de entrega**: o `.gitattributes` a exclui do `git archive`.

| Arquivo | O que é |
| --- | --- |
| `relatorio_final_6paginas.md` | Rascunho do texto final (6 páginas); dá para ler direto no GitHub |
| `previa_6paginas.pdf` | Prévia em PDF desse rascunho (30/11) |
| `figuras/` | Figuras 1 e 2 do relatório (matrizes de confusão; acertos que viram erros) |

O PDF que vai para a entrega fica em outro lugar: `entrega/relatorio.pdf`, ao lado dos dois CSVs de predição. Hoje ele ainda é a versão gerada em 26/11.

## Como fechar a versão final

1. Editem o texto aqui e exportem o PDF final com, no máximo, 6 páginas.
2. Salvem o PDF por cima de `entrega/relatorio.pdf`, com esse mesmo nome.
3. Commitem e rodem `python run.py zip`. O zip só aceita código commitado e leva, na raiz, `relatorio.pdf` e os dois CSVs.

Pendente no texto: na seção 9 (AI-Assisted Engineering), os outros usos de IA de cada integrante.
