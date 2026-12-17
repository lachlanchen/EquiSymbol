"""Restore a visual reader with the original glyph, completion and writing pathways."""

from copy import deepcopy
from . import grouped_reading as core, layout_camera, visual_cache
from .visual_language import VisualLanguage, _IntegratedPen, EYE, PARAMETERS, small_pen, checkpoint


class GroupedLanguage(VisualLanguage):
    @classmethod
    def load(
        cls,
        reader_weights,
        reader_sha256,
        writer_weights,
        writer_sha256,
        *,
        arm,
        certificate,
        camera,
        table=None,
        device="cpu",
        fuse=True,
    ):
        """Authenticate the camera against its original input tensors, without read-only shifts."""
        r = core.restore(reader_weights, reader_sha256, arm, device, fuse=fuse)
        if len(r.layer.blocks) != 1:
            raise ArithmeticError("Expected a single long block")
        reference = r.layer
        plain = r.layer.plain()
        if reference.kind == "grouped":
            shared = {id(t): t for t in [*reference.parameters(), *reference.buffers()]}
            shared[id(reference.encoder)] = plain
            original = deepcopy(reference, shared)
        else:
            original = reference
        tensors = core.kept(reference.state_dict())
        if set(original.state_dict()) != set(tensors) or any(
            tensors[k].data_ptr() != v.data_ptr() for k, v in original.state_dict().items()
        ):
            raise ArithmeticError("Camera view lost the original visual matrices")
        base = core.Reader(original, r.eye, "shared", reader_sha256)
        base, layer = layout_camera.components(base, certificate, camera, table=table)
        if table is not None:
            r = visual_cache.PreparedReader(r, base.fixed)
        pen = _IntegratedPen(writer_weights, writer_sha256, r, device)
        return cls(r, pen, layer, device)

    def inventory(self):
        """Materialize the scan layer too. Count weights by distinct storage."""
        eye = self.context.eye
        if (
            self.writer.writer.camera is not eye
            or self.writer.readout.net is not self.context.layer.names
        ):
            raise ArithmeticError("The two legs no longer share the optical and spelling weights")
        paths = dict(
            eye=eye,
            trunk_and_heads=self.context.layer,
            writer=self.writer.writer.model,
            line_camera=self.layer.eye.net,
        )
        counts = {}
        unique = {}
        fixed = {}
        for k, net in paths.items():
            if net.training:
                raise ValueError("Require frozen serving networks")
            counts[k] = sum(p.numel() for p in net.parameters())
            for p in net.parameters():
                pointer = p.untyped_storage().data_ptr()
                if pointer in unique:
                    raise ValueError("Duplicate storage inside independent components")
                unique[pointer] = p
            for t in net.buffers():
                if t.numel():
                    fixed[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        from .visual_features import FeatureReader, PARAMETERS as CAMERA

        features = isinstance(self.layer.eye, FeatureReader)
        if features and self.layer.eye.context != self.context.fit:
            raise ValueError("Stale visual references")
        n = sum(counts.values())
        if counts != dict(
            eye=EYE,
            trunk_and_heads=PARAMETERS
            - EYE
            - core.FREED
            + (core.ADDED if self.context.layer.kind == "grouped" else 0),
            writer=small_pen.PARAMETERS,
            line_camera=CAMERA if features else 247220,
        ):
            raise ValueError("Unexpected visual model size")
        return dict(
            **counts,
            reading_arm=self.context.layer.kind,
            fusion_bytes=sum(
                m.merged.numel() * m.merged.element_size()
                for m in self.context.layer.modules()
                if isinstance(m, core.Shift) and m.merged is not None
            ),
            total=n,
            learned_bytes=sum(t.numel() * t.element_size() for t in unique.values()),
            buffer_storage_bytes=sum(fixed.values()),
            reader_weights=self.context.fit,
            writer_weights=self.writer.digest,
            camera_file=self.layer.weights[1],
            optical_table=getattr(getattr(self.context, "fixed", None), "signature", None),
            camera_mode=self.layer.eye.learning if features else "local",
            visual_cache=self.layer.eye.space.memory() if features else None,
            palette=checkpoint.BANK,
            arm=self.context.arm,
            shared_spelling=sum(p.numel() for p in self.writer.readout.net.parameters()),
            locked=not any(p.requires_grad for p in unique.values()),
        )
