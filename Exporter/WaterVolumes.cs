using System.IO;
using CUE4Parse.UE4.Assets;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Objects.Core.Math;
using CUE4Parse.UE4.Objects.PhysicsEngine;
using CUE4Parse.UE4.Objects.UObject;
using Newtonsoft.Json.Linq;
using Serilog;

namespace Exporter
{
    // Writes every physics volume with bWaterVolume set to {exportFolder}/_water_volumes/{mapName}.json.
    // The game decides swimming and vehicle water damage from these, not from the visible water planes, and the
    // volume's top sits at a different height above the water from one lake to the next.
    // One entry per convex element: world XY of its vertices (cm) plus its top and bottom Z (cm), with the same
    // per-region Z offset as the heightmaps.
    internal static class WaterVolumes
    {
        public static void Write(Package pkg, string exportFolder, string mapName)
        {
            double zOffsetCm = Constants.GetHeightOffset(mapName);
            var entries = new JArray();

            foreach (var lazy in pkg.ExportsLazy)
            {
                UObject? actor = null;
                try { actor = lazy.Value; } catch { continue; }
                if (actor == null || !actor.GetOrDefault("bWaterVolume", false)) continue;

                try { AddVolume(actor, zOffsetCm, entries); }
                catch (Exception ex)
                {
                    Log.Warning("  Water volume '{0}' skipped: {1}", actor.Name, ex.Message);
                }
            }

            string dir = Path.Combine(exportFolder, "_water_volumes");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, mapName + ".json");
            File.WriteAllText(path, JsonOutput.Serialize(new JObject { ["volumes"] = entries }));
            Log.Information("Wrote {0} ({1} water volume element(s))", path, entries.Count);
        }

        // Relative transforms composed up the AttachParent chain (some sea volumes are attached to the ocean mesh),
        // the way FTransform multiplies: scales per axis, the child's location through the parent's whole transform.
        private static (double[] loc, double[,] rot, double[] scale) WorldTransform(UObject component)
        {
            var (loc, rot, scale) = Relative(component);
            var parent = component.GetOrDefault<FPackageIndex>("AttachParent")?.Load<UObject>();
            for (int depth = 0; parent != null && depth < 32; depth++)
            {
                var (pl, pr, ps) = Relative(parent);
                var moved = TransformMath.MatVecMul(pr, [loc[0] * ps[0], loc[1] * ps[1], loc[2] * ps[2]]);
                loc   = [moved[0] + pl[0], moved[1] + pl[1], moved[2] + pl[2]];
                rot   = TransformMath.MatMul(pr, rot);
                scale = [scale[0] * ps[0], scale[1] * ps[1], scale[2] * ps[2]];
                parent = parent.GetOrDefault<FPackageIndex>("AttachParent")?.Load<UObject>();
            }
            return (loc, rot, scale);
        }

        private static (double[] loc, double[,] rot, double[] scale) Relative(UObject c)
        {
            var l = c.GetOrDefault("RelativeLocation", FVector.ZeroVector);
            var s = c.GetOrDefault("RelativeScale3D",  FVector.OneVector);
            var r = c.GetOrDefault("RelativeRotation", FRotator.ZeroRotator);
            return ([l.X, l.Y, l.Z], TransformMath.RotationMatrix(r.Pitch, r.Yaw, r.Roll), [s.X, s.Y, s.Z]);
        }

        private static void AddVolume(UObject actor, double zOffsetCm, JArray entries)
        {
            var brush = actor.GetOrDefault<FPackageIndex>("BrushComponent")?.Load<UObject>();
            var body  = brush?.GetOrDefault<FPackageIndex>("BrushBodySetup")?.Load<UBodySetup>();
            if (brush == null || body?.AggGeom == null)
            {
                Log.Warning("  Water volume '{0}' has no brush collision, skipping.", actor.Name);
                return;
            }

            var (loc, R, scale) = WorldTransform(brush);

            foreach (var elem in body.AggGeom.ConvexElems)
            {
                if (elem.VertexData.Length < 4) continue;

                var xy = new JArray();
                double top = double.NegativeInfinity, bottom = double.PositiveInfinity;
                foreach (var v in elem.VertexData)
                {
                    var w = TransformMath.MatVecMul(R, [v.X * scale[0], v.Y * scale[1], v.Z * scale[2]]);
                    xy.Add(new JArray(Math.Round(w[0] + loc[0], 2), Math.Round(w[1] + loc[1], 2)));
                    double z = w[2] + loc[2] + zOffsetCm;
                    top    = Math.Max(top, z);
                    bottom = Math.Min(bottom, z);
                }

                entries.Add(new JObject
                {
                    ["name"]   = actor.Name,
                    ["top"]    = Math.Round(top, 2),
                    ["bottom"] = Math.Round(bottom, 2),
                    ["xy"]     = xy,
                });
            }
        }
    }
}
