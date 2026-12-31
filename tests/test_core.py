from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from privacy_reconstruction.diffusion.flow_matching import (
    estimate_data,
    interpolate,
    velocity_target,
)
from privacy_reconstruction.diffusion.solvers import euler_solve, heun_solve
from privacy_reconstruction.losses.identity import (
    CosineHingePrivacyLoss,
    NormalizedL2PrivacyLoss,
    ReciprocalAngularLoss,
)
from privacy_reconstruction.models.temporal import build_temporal_refiner
from privacy_reconstruction.models.compact_mmdit import CompactMMDiT
from privacy_reconstruction.models.flux_pretrained import (
    OFFICIAL_FLUX_FILL_PARAMS,
    PrivacyConditionProjector,
    pack_flux_latent,
    unpack_flux_latent,
)
from privacy_reconstruction.models.vae_adapter import FluxAEConfig, FluxVAEAdapter
from privacy_reconstruction.models.restoration import (
    FixedMarkerAuthorizationGate,
    KeyConditionedRestorer,
)
from privacy_reconstruction.losses.restoration import (
    correct_query_restoration_loss,
    wrong_query_resistance_loss,
)
from privacy_reconstruction.models.recovered_pre_watermark import (
    FillConditionBuilder,
    build_fill_tokens,
    unpack_velocity,
)
from privacy_reconstruction.models.riddle_baseline import RiDDLEAssetSpec
from privacy_reconstruction.models.watermark import (
    ConditionalWatermarkAdapter,
    KeyEncoder,
    WatermarkExtractor,
)



class FlowMatchingTests(unittest.TestCase):
    def test_official_fill_contract_cannot_regress_to_schnell(self) -> None:
        params = OFFICIAL_FLUX_FILL_PARAMS
        self.assertEqual(params.in_channels, 384)
        self.assertEqual(params.out_channels, 64)
        self.assertEqual(params.hidden_size, 3072)
        self.assertEqual(params.num_heads, 24)
        self.assertEqual(params.depth, 19)
        self.assertEqual(params.depth_single_blocks, 38)
        self.assertEqual(params.axes_dim, (16, 56, 56))
        self.assertTrue(params.guidance_embed)

    def test_endpoint_and_clean_estimate(self) -> None:
        data = torch.randn(2, 4, 8, 8)
        noise = torch.randn_like(data)
        t = torch.tensor([0.0, 1.0])
        mixed = interpolate(data, noise, t)
        self.assertTrue(torch.allclose(mixed[0], data[0]))
        self.assertTrue(torch.allclose(mixed[1], noise[1]))
        recovered = estimate_data(mixed, velocity_target(data, noise), t)
        self.assertTrue(torch.allclose(recovered, data, atol=1e-6))

    def test_few_step_solvers_have_correct_direction(self) -> None:
        data = torch.randn(2, 4, 8, 8)
        noise = torch.randn_like(data)
        constant_velocity = noise - data

        def model(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return constant_velocity

        self.assertTrue(torch.allclose(euler_solve(model, noise, steps=2), data, atol=1e-6))
        self.assertTrue(torch.allclose(heun_solve(model, noise, steps=2), data, atol=1e-6))


class IdentityLossTests(unittest.TestCase):
    def test_reciprocal_angular_prefers_separation(self) -> None:
        source = torch.tensor([[1.0, 0.0]], requires_grad=True)
        same = torch.tensor([[1.0, 0.0]])
        opposite = torch.tensor([[-1.0, 0.0]])
        loss = ReciprocalAngularLoss()
        self.assertGreater(loss(source, same).item(), loss(source, opposite).item())
        loss(source, same).backward()
        self.assertTrue(torch.isfinite(source.grad).all())

    def test_cosine_and_normalized_l2_hinges_match_decision(self) -> None:
        source = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        candidate = torch.tensor([[0.9, 0.1], [-1.0, 0.0]])
        cosine = CosineHingePrivacyLoss(margin=0.2)(source, candidate)
        l2 = NormalizedL2PrivacyLoss(cosine_margin=0.2)(source, candidate)
        self.assertGreater(cosine.item(), 0.0)
        self.assertGreater(l2.item(), 0.0)


class WatermarkTests(unittest.TestCase):
    def test_film_residual_is_input_conditioned(self) -> None:
        torch.manual_seed(7)
        bits = torch.randint(0, 2, (2, 16)).float()
        key_encoder = KeyEncoder(16, 32, hidden_dim=32)
        adapter = ConditionalWatermarkAdapter(8, 32, hidden_channels=32)
        extractor = WatermarkExtractor(8, 16, hidden_channels=32)
        key = key_encoder(bits)
        latent_a = torch.randn(2, 8, 8, 8, requires_grad=True)
        latent_b = latent_a.detach() + 0.5
        residual_a = adapter(latent_a, key)
        residual_b = adapter(latent_b, key)
        self.assertEqual(residual_a.shape, latent_a.shape)
        self.assertFalse(torch.allclose(residual_a, residual_b))
        self.assertEqual(extractor(latent_a + 0.01 * residual_a).shape, bits.shape)
        residual_a.square().mean().backward()
        self.assertTrue(torch.isfinite(latent_a.grad).all())


class PretrainedFluxAdapterTests(unittest.TestCase):
    def test_condition_and_latent_token_contracts(self) -> None:
        latent = torch.randn(2, 16, 32, 32)
        identity = torch.randn(2, 512)
        key = torch.randn(2, 128)
        projector = PrivacyConditionProjector(context_dim=128, vector_dim=64, hidden_dim=32)
        context, vector, context_ids = projector(latent, identity, key)
        tokens, image_ids = pack_flux_latent(latent)
        recovered = unpack_flux_latent(tokens, height=32, width=32)
        self.assertEqual(context.shape, (2, 18, 128))
        self.assertEqual(vector.shape, (2, 64))
        self.assertEqual(context_ids.shape, (2, 18, 3))
        self.assertEqual(tokens.shape, (2, 256, 64))
        self.assertEqual(image_ids.shape, (2, 256, 3))
        self.assertTrue(torch.equal(latent, recovered))

    def test_condition_projector_respects_bfloat16_parameter_dtype(self) -> None:
        projector = PrivacyConditionProjector(
            context_dim=128, vector_dim=64, hidden_dim=32
        ).to(dtype=torch.bfloat16)
        latent = torch.randn(2, 16, 32, 32, dtype=torch.bfloat16)
        identity = torch.randn(2, 512, dtype=torch.bfloat16)
        key = torch.randn(2, 128, dtype=torch.bfloat16)
        context, vector, context_ids = projector(latent, identity, key)
        self.assertEqual(context.dtype, torch.bfloat16)
        self.assertEqual(vector.dtype, torch.bfloat16)
        self.assertEqual(context_ids.dtype, torch.bfloat16)

    def test_condition_projector_starts_at_zero_with_reachable_gradients(self) -> None:
        projector = PrivacyConditionProjector(
            context_dim=128, vector_dim=64, hidden_dim=32
        )
        latent = torch.randn(2, 16, 8, 8)
        identity = torch.randn(2, 512)
        key = torch.randn(2, 128)
        context, vector, _ = projector(latent, identity, key)
        self.assertTrue(torch.equal(context, torch.zeros_like(context)))
        self.assertTrue(torch.equal(vector, torch.zeros_like(vector)))
        (context.sum() + vector.sum()).backward()
        final_layers = (
            projector.latent_projection[-1],
            projector.identity_projection[-1],
            projector.key_projection[-1],
            projector.vector_projection[-1],
        )
        self.assertTrue(all(layer.weight.grad is not None for layer in final_layers))


class FluxVAEAdapterTests(unittest.TestCase):
    def test_encode_decode_follow_bfloat16_module_dtype(self) -> None:
        adapter = FluxVAEAdapter.__new__(FluxVAEAdapter)
        torch.nn.Module.__init__(adapter)
        adapter.config = FluxAEConfig()
        adapter.ae = torch.nn.Module()
        adapter.ae.encoder = torch.nn.Conv2d(3, 32, kernel_size=1).to(torch.bfloat16)
        adapter.ae.decoder = torch.nn.Conv2d(16, 3, kernel_size=1).to(torch.bfloat16)
        images = torch.randn(2, 3, 8, 8, dtype=torch.float32)
        latents = adapter.encode(images)
        reconstructed = adapter.decode(latents.float())
        self.assertEqual(latents.dtype, torch.bfloat16)
        self.assertEqual(reconstructed.dtype, torch.bfloat16)


class TemporalTests(unittest.TestCase):
    def test_available_variants_shape_and_gradient(self) -> None:
        for name in ("none", "convlstm", "conv3d"):
            with self.subTest(name=name):
                latents = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
                module = build_temporal_refiner(name, 8)
                refined, _ = module(latents)
                self.assertEqual(refined.shape, latents.shape)
                refined.mean().backward()
                self.assertTrue(torch.isfinite(latents.grad).all())

    def test_mamba_is_real_or_explicitly_unavailable(self) -> None:
        try:
            module = build_temporal_refiner("mamba", 8, model_dim=32)
        except ImportError as error:
            self.assertIn("mamba_ssm", str(error))
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            self.skipTest("Installed mamba_ssm wheel requires CUDA")
        module = module.to(device)
        latents = torch.randn(1, 4, 8, 4, 4, device=device)
        refined, _ = module(latents)
        self.assertEqual(refined.shape, latents.shape)


class ReconstructedModelTests(unittest.TestCase):
    def test_compact_mmdit_shape_and_gradient(self) -> None:
        model = CompactMMDiT(latent_channels=8, key_dim=16, dim=64, depth=2, heads=4)
        latent = torch.randn(2, 8, 16, 16, requires_grad=True)
        output = model(
            latent,
            torch.tensor([0.2, 0.8]),
            conditioning=torch.randn_like(latent),
            key_embedding=torch.randn(2, 16),
        )
        self.assertEqual(output.shape, latent.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_restorer_is_key_conditioned(self) -> None:
        model = KeyConditionedRestorer(8, 16, hidden_channels=32)
        latent = torch.randn(2, 8, 8, 8, requires_grad=True)
        self.assertTrue(torch.equal(model(latent, torch.zeros(2, 16)), latent))
        with torch.no_grad():
            model.output.weight.normal_(0, 0.01)
        first = model(latent, torch.zeros(2, 16))
        second = model(latent, torch.ones(2, 16))
        self.assertEqual(first.shape, latent.shape)
        self.assertFalse(torch.allclose(first, second))
        first.mean().backward()
        self.assertTrue(torch.isfinite(latent.grad).all())

    def test_authorization_gate_rejects_wrong_query_without_restoration(self) -> None:
        marker = torch.tensor([1, 0, 1, 1]).float()
        gate = FixedMarkerAuthorizationGate(marker)
        anonymous = torch.zeros(2, 8, 4, 4)
        candidate = torch.ones_like(anonymous)
        queries = torch.tensor([[1, 0, 1, 1], [1, 0, 0, 1]]).float()
        delivered, authorized, accuracy = gate(anonymous, candidate, queries)
        self.assertEqual(authorized.tolist(), [True, False])
        self.assertTrue(torch.equal(delivered[0], candidate[0]))
        self.assertTrue(torch.equal(delivered[1], anonymous[1]))
        self.assertEqual(accuracy.tolist(), [1.0, 0.75])

    def test_restoration_losses_have_expected_direction(self) -> None:
        source_latent = torch.ones(2, 4, 2, 2)
        anonymous_latent = torch.zeros_like(source_latent)
        source_image = torch.ones(2, 3, 4, 4)
        source_identity = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        correct = correct_query_restoration_loss(
            source_latent=source_latent,
            restored_latent=source_latent,
            source_image=source_image,
            restored_image=source_image,
            source_identity=source_identity,
            restored_identity=source_identity,
        )
        wrong = wrong_query_resistance_loss(
            anonymous_latent=anonymous_latent,
            wrong_restored_latent=source_latent,
            source_identity=source_identity,
            wrong_restored_identity=source_identity,
            identity_margin=0.2,
        )
        self.assertAlmostEqual(correct["total"].item(), 0.0, places=6)
        self.assertGreater(wrong["total"].item(), 1.0)


class RecoveredPreWatermarkTests(unittest.TestCase):
    def test_fill_contract_is_384_input_and_64_output(self) -> None:
        noisy = torch.randn(2, 16, 32, 32)
        masked = torch.randn_like(noisy)
        mask = torch.randint(0, 2, (2, 1, 256, 256)).float()
        batch = build_fill_tokens(noisy, masked, mask)
        self.assertEqual(batch.model_input.shape, (2, 256, 384))
        self.assertEqual(batch.noisy_tokens.shape, (2, 256, 64))
        self.assertEqual(batch.masked_tokens.shape, (2, 256, 64))
        self.assertEqual(batch.mask_tokens.shape, (2, 256, 256))
        self.assertEqual(batch.image_ids.shape, (2, 256, 3))
        velocity_tokens = torch.randn(2, 256, 64)
        self.assertEqual(
            unpack_velocity(velocity_tokens, height=32, width=32).shape,
            noisy.shape,
        )

    def test_context_dimension_mismatch_is_closed_explicitly(self) -> None:
        builder = FillConditionBuilder(clip_dim=768, context_dim=128, vector_dim=64)
        conditions = builder(
            torch.randn(2, 512),
            torch.randn(2, 768),
            stochastic_code=torch.randn(2, 512),
        )
        self.assertEqual(conditions.context.shape, (2, 2, 128))
        self.assertEqual(conditions.context_ids.shape, (2, 2, 3))
        self.assertEqual(conditions.vector.shape, (2, 64))
        (conditions.context.mean() + conditions.vector.mean()).backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in builder.parameters())
        )

    def test_missing_riddle_assets_are_explicitly_blocked(self) -> None:
        root = PROJECT_ROOT / "tmp" / "missing_riddle_assets_for_test"
        spec = RiDDLEAssetSpec(
            e4e=root / "e4e.pt",
            stylegan2=root / "stylegan.pt",
            arcface_ir_se50=root / "arcface.pth",
            mapper=root / "mapper.pt",
        )
        report = spec.audit()
        self.assertFalse(report["ready"])
        with self.assertRaises(FileNotFoundError):
            spec.require()


if __name__ == "__main__":
    unittest.main(verbosity=2)
