# NVIDIA Open Model License Agreement

- Applies to: the PwP model weights (`PwP-Stage1-360`, `PwP-Stage2-Driving`), which are derived from
  NVIDIA Cosmos models, and the NVIDIA Cosmos components that PwP downloads at run time.
- Version: Last Modified October 24, 2025.
- Full text: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/

This file quotes two clauses verbatim. It is not the whole Agreement; read the full text at the URL
above. A copy of the Agreement must accompany any redistribution of the model (section 3).

## Section 2.1 (Conditions for Use)

> The Model and any Derivative Model are subject to additional terms as described in Section 2 and
> Section 3 of this Agreement and govern Your use. If You institute copyright or patent litigation
> against any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Model or
> a Derivative Model constitutes direct or contributory copyright or patent infringement, then any
> licenses granted to You under this Agreement for that Model or Derivative Model will terminate as of
> the date such litigation is filed. If You bypass, disable, reduce the efficacy of, or circumvent any
> technical limitation, safety guardrail or associated safety guardrail hyperparameter, encryption,
> security, digital rights management, or authentication mechanism (collectively "Guardrail")
> contained in the Model without a substantially similar Guardrail appropriate for your use case, your
> rights under this Agreement will automatically terminate. NVIDIA may indicate in relevant
> documentation that a Model is a Special-Purpose Model. NVIDIA may update this Agreement to comply
> with legal and regulatory requirements at any time and You agree to either comply with any updated
> license or cease Your copying, use, and distribution of the Model and any Derivative Model.

PwP keeps the Cosmos guardrails on by default. `pwp_run.py --disable_guardrails` turns them off; use
it only with a substantially similar guardrail of your own.

## Section 3 (Redistribution)

> You may reproduce and distribute copies of the Model or Derivative Models thereof in any medium,
> with or without modifications, provided that You meet the following conditions:
>
> If you distribute the Model, You must give any other recipients of the Model a copy of this
> Agreement and include the following attribution notice within a "Notice" text file with such copies:
> "Licensed by NVIDIA Corporation under the NVIDIA Open Model License";
>
> If you distribute or make available a NVIDIA Cosmos Model, or a product or service (including an
> AI model) that contains or uses a NVIDIA Cosmos Model, use a NVIDIA Cosmos Model to create a
> Derivative Model, or use a NVIDIA Cosmos Model or its outputs to create, train, fine tune, or
> otherwise improve an AI model, you will include "Built on NVIDIA Cosmos" on a related website, user
> interface, blogpost, about page, or product documentation; and
>
> You may add Your own copyright statement to Your modifications and may provide additional or
> different license terms and conditions for use, reproduction, or distribution of Your
> modifications, or for any such Derivative Models as a whole, provided Your use, reproduction, and
> distribution of the Model otherwise complies with the conditions stated in this Agreement.

The three conditions are sections 3.1, 3.2 and 3.3 of the official numbering. The notice text of section 3.1 is in `NOTICE`. "Built on NVIDIA Cosmos" (section 3.2) is in
`README.md` and `NOTICE`.
