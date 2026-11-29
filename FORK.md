# Fork pessoal (Angelo90810)

Fork de [itechmeat/open-second-brain](https://github.com/itechmeat/open-second-brain) ajustado para uso no Hermes do Windows. `upstream` = itechmeat; as mudanças ficam na `main` deste fork, junto com o upstream (merge de 25 commits em 2026-11-17, v1.98.0).

## Mudanças em relação ao upstream

1. **Recall por mensagem traz a regra, não a trilha de evidência.** `brain_context_pack` removia nada do corpo das preferências escritas pelo `dream`, que só contém `## Origin` / `## Recent applications` / `## Recent violations` (listas de wikilinks). Agora essas seções saem e, se nada mais sobrar, o item injeta o `principle` da preferência (`renderBeliefBody` em `src/core/brain/context-pack.ts`). Páginas sem trilha de evidência ficam idênticas.
2. **Recall por mensagem sem duplicar o `active.md`.** O provider do Hermes descarta itens cujo `pref-*` já está em `Brain/active.md` (que a sessão já recebe) e itens `ret-*` (aposentados).
3. **Recall por mensagem configurável** (variáveis no `.env` do perfil Hermes):

   | Variável | Padrão | Efeito |
   |---|---|---|
   | `OPEN_SECOND_BRAIN_PREFETCH` | `true` | `false`/`0`/`off` desliga o recall por mensagem (o lembrete de identidade continua) |
   | `OPEN_SECOND_BRAIN_PREFETCH_MAX_TOKENS` | `1024` | orçamento de tokens do recall por mensagem |
   | `OPEN_SECOND_BRAIN_PREFETCH_SKIP_ACTIVE` | `true` | descarta preferências já presentes em `Brain/active.md` |
   | `OPEN_SECOND_BRAIN_PREFETCH_SKIP_RETIRED` | `true` | descarta crenças aposentadas (`ret-*`) |

4. **Sem WARNING `register_health_check` no Hermes.** O coletor de provedores de memória do Hermes responde a qualquer `register_*` via `__getattr__`; o plugin agora só chama um método de health check que a classe do contexto realmente define.
5. **Embeddings locais de verdade, dentro do processo** (`src/core/search/embeddings/local-transformer-provider.ts`). O provider `local` ganhou um modo transformer, ligado pela chave própria `embedding_local_model` (env `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_MODEL`). Ele roda um modelo ONNX via `@huggingface/transformers` (dependência opcional) **no próprio processo do o2b**: sem servidor, sem chave, sem cota, sem filtro de conteúdo, e nada fica residente — o modelo carrega no primeiro `embed()` e sai junto com o processo. A única rede é o download único do modelo para `%LOCALAPPDATA%\open-second-brain\models` (ou `$XDG_CACHE_HOME/open-second-brain/models`).
   - Sem `embedding_local_model`, o `local` continua sendo o hashing de antes; `embedding_model` segue ignorado pelo `local` (contrato do upstream), então um modelo remoto esquecido na config nunca troca o embedder.
   - Presets curados mapeiam para os exports ONNX (`intfloat/multilingual-e5-small` → `Xenova/multilingual-e5-small`, 384 dims, janela 512); prefixos `query:`/`passage:` do e5, janela e dimensão vêm do mesmo catálogo do `openai-compat`. Preço tratado como 0 (é local).
   - Config recomendada:

     ```yaml
     search_semantic_enabled: "true"
     embedding_provider: "local"
     embedding_local_model: "intfloat/multilingual-e5-small"
     ```

   | Variável | Padrão | Efeito |
   |---|---|---|
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_MODEL` | — | liga o transformer local (mesmo que `embedding_local_model`) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_DTYPE` | `q8` | quantização do ONNX (`q8`, `fp16`, `fp32`...) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_CACHE_DIR` | cache da máquina | onde os modelos ficam |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_OFFLINE` | — | `1` proíbe download (só usa o cache) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_BATCH` | `8` | trechos por lote (8 mediu mais rápido e ~200 MB mais leve que 32) |
   | `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS` | `300000` | descarrega o modelo após esse tempo sem uso (`0` mantém carregado) — o servidor MCP não segura ~450 MB enquanto ninguém busca |

   Medido em 2026-11-29 numa cópia do angelo-vault (722 arquivos, 2.635 trechos, `CHUNK_SIZE=350`): reindex completo em 2min47s sem nenhum erro; consulta ~1,4 s (carga do modelo ~0,6 s); memória ~450 MB com o modelo carregado. Em 12 consultas em português com resposta conhecida, a busca híbrida achou a nota certa no top-3 em 9 (top-1 em 5), contra 7 (top-1 em 4) da busca só por palavra.

   Teste com o modelo real (baixa ~130 MB uma vez): `O2B_TEST_LOCAL_TRANSFORMER=1 bun test tests/core/search/embeddings.local-transformer.test.ts`.

## Atualizar a partir do upstream

Automático: cron `o2b-upstream-sync` (diário às 9h) roda `scripts/o2b-upstream-sync.sh`, que só publica depois de `tsc` e dos testes TS/Python passarem — falhas herdadas do upstream não bloqueiam, falha nova bloqueia e desfaz.

Manual:

```bash
git fetch upstream
git merge upstream/main      # resolver conflitos mantendo as mudanças acima
bun test tests/core/brain/context-pack*
python -m unittest discover -s tests/python -t .
git push origin main
```
