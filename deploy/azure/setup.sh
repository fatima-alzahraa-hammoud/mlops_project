#!/usr/bin/env bash
# One-time creation of the Azure resources for the production service.
# Run once, from the repo root, after `az login`:
#
#     bash deploy/azure/setup.sh
#
# Afterwards every deploy only UPDATES the app (see .github/workflows/deploy.yml).
# Safe to re-run: existing resources are kept.
set -euo pipefail
# Git Bash on Windows rewrites arguments that start with "/" (like Azure IDs
# "/subscriptions/...") into Windows paths. Turn that off; no effect on Linux.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"

RG="${RG:-tajweed-rg}"
LOCATION="${LOCATION:-francecentral}"
ENV_NAME="${ENV_NAME:-tajweed-env}"
APP_NAME="tajweed-app"
IMAGE="${IMAGE:-ghcr.io/fatima-alzahraa-hammoud/mlops_project:staging}"

echo "== Subscription: $(az account show --query name -o tsv)"

echo "== Register the resource providers we use (Container Apps, logs, storage, identity)"
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait
az provider register --namespace Microsoft.Storage --wait
az provider register --namespace Microsoft.ManagedIdentity --wait

echo "== Resource group $RG in $LOCATION"
az group create --name "$RG" --location "$LOCATION" --output none

echo "== Container Apps environment $ENV_NAME (creates a Log Analytics workspace for the logs)"
if ! az containerapp env show --name "$ENV_NAME" --resource-group "$RG" --output none 2>/dev/null; then
  az containerapp env create --name "$ENV_NAME" --resource-group "$RG" --location "$LOCATION" --output none
fi
ENV_ID="$(az containerapp env show --name "$ENV_NAME" --resource-group "$RG" --query id -o tsv)"

echo "== Container app $APP_NAME"
if az containerapp show --name "$APP_NAME" --resource-group "$RG" --output none 2>/dev/null; then
  echo "   already exists: not changed (deploys update it)"
else
  tmp="deploy/azure/.rendered-containerapp.yaml"   # relative path: works for Windows az too
  LOCATION="$LOCATION" ENV_ID="$ENV_ID" IMAGE="$IMAGE" \
    python -c "import os,sys; sys.stdout.write(os.path.expandvars(open('deploy/azure/containerapp.yaml').read()))" > "$tmp"
  az containerapp create --name "$APP_NAME" --resource-group "$RG" --yaml "$tmp" --output none
  rm -f "$tmp"
fi

echo "== Blob storage for the DVC remote (dataset versions v1, v2, ...)"
# Our own storage account (no expiring third-party token). The name must be globally
# unique, so it is derived from the subscription id: same name on every re-run.
SUB_ID="$(az account show --query id -o tsv)"
STORAGE="${STORAGE:-tajweeddvc${SUB_ID:0:8}}"
if ! az storage account show --name "$STORAGE" --resource-group "$RG" --output none 2>/dev/null; then
  az storage account create --name "$STORAGE" --resource-group "$RG" --location "$LOCATION" \
    --sku Standard_LRS --kind StorageV2 --min-tls-version TLS1_2 \
    --allow-blob-public-access false --output none
fi
# private container "dvc" (DVC remote URL: azure://dvc)
az storage container create --account-name "$STORAGE" --name dvc --auth-mode key --output none
echo "   storage account: $STORAGE   container: dvc   (DVC remote: azure://dvc)"

echo "== Deploy identity for GitHub Actions (OIDC, no password)"
# A user-assigned managed identity is a normal resource in the resource group, so it
# needs no Entra ID directory permission (creating a service principal does, and is
# blocked on our university tenant). GitHub Actions logs in as this identity with a
# short-lived OIDC token, accepted only for workflows of our repo on `main`.
IDENTITY="tajweed-github-deployer"
GITHUB_REPO="${GITHUB_REPO:-fatima-alzahraa-hammoud/mlops_project}"
if ! az identity show --name "$IDENTITY" --resource-group "$RG" --output none 2>/dev/null; then
  az identity create --name "$IDENTITY" --resource-group "$RG" --location "$LOCATION" --output none
fi
# Two trusted subjects: pushes to main, and jobs that use the GitHub
# environment "production" (deploy.yml does; GitHub then signs the token with
# the environment instead of the branch).
# GitHub now signs tokens with the owner and repo numeric IDs in the subject:
# repo:<owner>@<owner_id>/<repo>@<repo_id>:...  (the old name-only form is kept too).
# Azure compares subjects exactly, so a missing format fails with AADSTS700213.
OWNER="${GITHUB_REPO%%/*}"; REPO="${GITHUB_REPO#*/}"
OWNER_ID="$(curl -s "https://api.github.com/users/${OWNER}" | python -c "import json,sys; print(json.load(sys.stdin)['id'])")"
REPO_ID="$(curl -s "https://api.github.com/repos/${GITHUB_REPO}" | python -c "import json,sys; print(json.load(sys.stdin)['id'])")"
REPO_WITH_IDS="${OWNER}@${OWNER_ID}/${REPO}@${REPO_ID}"
for pair in "github-main=repo:${GITHUB_REPO}:ref:refs/heads/main" \
            "github-production=repo:${GITHUB_REPO}:environment:production" \
            "github-main-ids=repo:${REPO_WITH_IDS}:ref:refs/heads/main" \
            "github-production-ids=repo:${REPO_WITH_IDS}:environment:production"; do
  cred="${pair%%=*}"; subject="${pair#*=}"
  if ! az identity federated-credential show --name "$cred" --identity-name "$IDENTITY" \
       --resource-group "$RG" --output none 2>/dev/null; then
    az identity federated-credential create --name "$cred" --identity-name "$IDENTITY" \
      --resource-group "$RG" --issuer "https://token.actions.githubusercontent.com" \
      --subject "$subject" --audiences "api://AzureADTokenExchange" --output none
  fi
done
PRINCIPAL_ID="$(az identity show --name "$IDENTITY" --resource-group "$RG" --query principalId -o tsv)"
RG_ID="$(az group show --name "$RG" --query id -o tsv)"
# Contributor on this resource group only: enough to update the app, nothing else
if [ -z "$(az role assignment list --assignee "$PRINCIPAL_ID" --scope "$RG_ID" --role Contributor --query '[].id' -o tsv)" ]; then
  for attempt in 1 2 3 4 5 6; do   # a new identity can take a minute to be visible
    if az role assignment create --assignee-object-id "$PRINCIPAL_ID" --assignee-principal-type ServicePrincipal \
         --role Contributor --scope "$RG_ID" --output none; then break; fi
    echo "   role assignment not possible yet, retrying in 20 s ($attempt/6)"; sleep 20
  done
fi

URL="https://$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
echo "== Done. Live URL: $URL"
echo
echo "Add these as GitHub repository secrets (they are IDs, not passwords):"
echo "   AZURE_CLIENT_ID       = $(az identity show --name "$IDENTITY" --resource-group "$RG" --query clientId -o tsv)"
echo "   AZURE_TENANT_ID       = $(az account show --query tenantId -o tsv)"
echo "   AZURE_SUBSCRIPTION_ID = $(az account show --query id -o tsv)"
echo "Set the app secrets once (DagsHub token, admin token): see DEPLOYMENT.md."
