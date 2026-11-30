"""Read-only batch IL extractor for MegaCrit.Sts2.Core.Models.Potions.

Uses .NET System.Reflection.Metadata via PowerShell (read-only PE metadata and
IL decoding only; never loads sts2.dll for execution) to dump every potion
class, its nested async/lambda types, CanonicalVars, enums, PotionModel base
defaults, and per-class canonical IL SHA-256 fingerprints in a single pass.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.assembly_facts import class_to_entity_id

DEFAULT_DLL = Path(
    r"D:\steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64\sts2.dll"
)

_CSHARP_EXTRACTOR = r"""
#nullable enable
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

public static class PotionIlExtractor
{
    private const string PotionsNamespace = "MegaCrit.Sts2.Core.Models.Potions";
    private const string DynamicVarsNamespace = "MegaCrit.Sts2.Core.Localization.DynamicVars.";

    public static void Run(string dllPath, string outJsonPath)
    {
        var assemblyBytes = File.ReadAllBytes(Path.GetFullPath(dllPath));
        var assemblySha = Convert.ToHexString(SHA256.HashData(assemblyBytes)).ToLowerInvariant();

        using var pe = new PEReader(ImmutableArray.Create(assemblyBytes));
        var reader = pe.GetMetadataReader();
        var names = new Names(reader);
        var opcodes = typeof(OpCodes)
            .GetFields(BindingFlags.Static | BindingFlags.Public)
            .Select(field => (OpCode)field.GetValue(null)!)
            .ToDictionary(op => (ushort)op.Value);

        var enums = new SortedDictionary<string, Dictionary<int, string>>(StringComparer.Ordinal);
        foreach (var handle in reader.TypeDefinitions)
        {
            var fullName = names.Type(handle);
            if (fullName.EndsWith(".PotionUsage", StringComparison.Ordinal)
                || fullName.EndsWith(".PotionRarity", StringComparison.Ordinal)
                || fullName.EndsWith(".TargetType", StringComparison.Ordinal)
                || fullName.EndsWith(".MultiplayerConstraint", StringComparison.Ordinal)
                || fullName.EndsWith(".CardType", StringComparison.Ordinal)
                || fullName.EndsWith(".CardRarity", StringComparison.Ordinal)
                || fullName.EndsWith(".PileType", StringComparison.Ordinal)
                || fullName.EndsWith(".ValueProp", StringComparison.Ordinal))
            {
                var map = ReadEnum(reader, handle);
                if (map.Count > 0)
                {
                    enums[fullName] = map;
                }
            }
        }

        object? baseModelInfo = null;
        var potions = new List<object>();

        foreach (var handle in reader.TypeDefinitions)
        {
            var definition = reader.GetTypeDefinition(handle);
            if (!definition.GetDeclaringType().IsNil)
            {
                continue;
            }
            var ns = reader.GetString(definition.Namespace);
            var clsName = reader.GetString(definition.Name);
            var isPotionModel = ns == "MegaCrit.Sts2.Core.Models" && clsName == "PotionModel";
            if (!isPotionModel && ns != PotionsNamespace)
            {
                continue;
            }

            var tree = new List<TypeDefinitionHandle>();
            CollectTree(reader, handle, tree);
            tree.Sort((a, b) => string.CompareOrdinal(names.Type(a), names.Type(b)));

            var overrides = new SortedSet<string>(StringComparer.Ordinal);
            foreach (var mh in definition.GetMethods())
            {
                var m = reader.GetMethodDefinition(mh);
                if ((m.Attributes & MethodAttributes.Virtual) != 0
                    && (m.Attributes & MethodAttributes.NewSlot) == 0)
                {
                    overrides.Add(reader.GetString(m.Name));
                }
            }

            var canonical = new StringBuilder();
            var rawIlBytes = new MemoryStream();
            var canonicalVars = new List<object>();
            var methodsDump = new List<object>();
            var calls = new SortedSet<string>(StringComparer.Ordinal);
            var typeRefs = new SortedSet<string>(StringComparer.Ordinal);
            var strings = new SortedSet<string>(StringComparer.Ordinal);

            foreach (var typeHandle in tree)
            {
                var typeName = names.Type(typeHandle);
                canonical.Append("type ").Append(typeName).Append('\n');
                var methods = reader.GetTypeDefinition(typeHandle).GetMethods()
                    .Select(h => (handle: h, key: names.MethodKey(h)))
                    .OrderBy(entry => entry.key, StringComparer.Ordinal);
                foreach (var (methodHandle, key) in methods)
                {
                    canonical.Append("method ").Append(key).Append('\n');
                    var method = reader.GetMethodDefinition(methodHandle);
                    if (method.RelativeVirtualAddress == 0)
                    {
                        continue;
                    }
                    var il = pe.GetMethodBody(method.RelativeVirtualAddress).GetILBytes()!;
                    rawIlBytes.Write(il, 0, il.Length);
                    var instructions = Decode(il, opcodes, names, reader);
                    if (typeHandle.Equals(handle) && reader.GetString(method.Name) == "get_CanonicalVars")
                    {
                        canonicalVars.AddRange(DecodeVars(instructions));
                    }
                    var lines = new List<string>(instructions.Count);
                    foreach (var (op, operand, operandKind) in instructions)
                    {
                        var line = string.IsNullOrEmpty(operand) ? op.Name! : (op.Name + " " + operand);
                        canonical.Append(op.Name).Append(' ').Append(operand).Append('\n');
                        lines.Add(line);
                        if (operandKind == "method") calls.Add(operand);
                        else if (operandKind == "type") typeRefs.Add(operand);
                        else if (operandKind == "string") strings.Add(operand);
                    }
                    methodsDump.Add(new
                    {
                        type = typeName,
                        method = key,
                        il = lines,
                    });
                }
            }

            var ownPrefix = names.Type(handle);
            var entry = new
            {
                class_name = clsName,
                @namespace = ns,
                base_type = definition.BaseType.IsNil ? null : names.Entity(definition.BaseType),
                is_abstract = (definition.Attributes & TypeAttributes.Abstract) != 0,
                overrides = overrides.ToArray(),
                canonical_vars = canonicalVars,
                calls = calls.Where(c => !c.StartsWith(ownPrefix, StringComparison.Ordinal)
                    && c.StartsWith("MegaCrit.Sts2.Core.", StringComparison.Ordinal)).ToArray(),
                types = typeRefs.Where(t => t.StartsWith("MegaCrit.Sts2.Core.", StringComparison.Ordinal)).ToArray(),
                strings = strings.ToArray(),
                fingerprint = Convert.ToHexString(
                    SHA256.HashData(Encoding.UTF8.GetBytes(canonical.ToString()))
                ).ToLowerInvariant(),
                raw_il_sha256 = Convert.ToHexString(
                    SHA256.HashData(rawIlBytes.ToArray())
                ).ToLowerInvariant(),
                methods = methodsDump,
            };

            if (isPotionModel)
            {
                baseModelInfo = entry;
            }
            else
            {
                potions.Add(entry);
            }
        }

        potions.Sort((a, b) => string.CompareOrdinal(
            (string)a.GetType().GetProperty("class_name")!.GetValue(a)!,
            (string)b.GetType().GetProperty("class_name")!.GetValue(b)!));

        var payload = new
        {
            assembly_sha256 = assemblySha,
            enums,
            base_model = baseModelInfo,
            potions,
        };
        var output = JsonSerializer.Serialize(payload, new JsonSerializerOptions
        {
            WriteIndented = true,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        });
        File.WriteAllText(outJsonPath, output.Replace("\r\n", "\n") + "\n", new UTF8Encoding(false));
    }

    private static Dictionary<int, string> ReadEnum(MetadataReader reader, TypeDefinitionHandle handle)
    {
        var result = new Dictionary<int, string>();
        var type = reader.GetTypeDefinition(handle);
        foreach (var fh in type.GetFields())
        {
            var field = reader.GetFieldDefinition(fh);
            var ch = field.GetDefaultValue();
            if (ch.IsNil) continue;
            var blob = reader.GetBlobReader(reader.GetConstant(ch).Value);
            int val = blob.Length switch
            {
                1 => blob.ReadByte(),
                2 => blob.ReadInt16(),
                _ => blob.ReadInt32(),
            };
            result[val] = reader.GetString(field.Name);
        }
        return result;
    }

    private static void CollectTree(MetadataReader reader, TypeDefinitionHandle handle, List<TypeDefinitionHandle> tree)
    {
        tree.Add(handle);
        foreach (var nested in reader.GetTypeDefinition(handle).GetNestedTypes())
        {
            CollectTree(reader, nested, tree);
        }
    }

    private static int? LoadedInt((OpCode op, string operand, string kind) instruction)
    {
        var name = instruction.op.Name ?? "";
        if (name == "ldc.i4.m1") return -1;
        if (name.StartsWith("ldc.i4.", StringComparison.Ordinal)
            && int.TryParse(name["ldc.i4.".Length..], out var inline)) return inline;
        if ((name == "ldc.i4.s" || name == "ldc.i4") && int.TryParse(instruction.operand, out var value)) return value;
        return null;
    }

    private static decimal? DecimalFrom(List<long> ints, string ctor)
    {
        if (ctor.EndsWith("/1", StringComparison.Ordinal) && ints.Count >= 1) return ints[^1];
        if (ctor.EndsWith("/5", StringComparison.Ordinal) && ints.Count >= 5)
        {
            return new decimal((int)ints[^5], (int)ints[^4], (int)ints[^3], ints[^2] != 0, (byte)ints[^1]);
        }
        return null;
    }

    private static List<object> DecodeVars(List<(OpCode op, string operand, string kind)> instructions)
    {
        var result = new List<object>();
        var ints = new List<long>();
        decimal? value = null;
        decimal? lastInt = null;
        string? name = null;

        foreach (var ins in instructions)
        {
            var loaded = LoadedInt(ins);
            if (loaded is int iv)
            {
                ints.Add(iv);
                lastInt = iv;
                continue;
            }
            if (ins.op.Name == "newobj" && ins.operand.StartsWith("System.Decimal::.ctor", StringComparison.Ordinal))
            {
                value = DecimalFrom(ints, ins.operand);
                ints.Clear();
                continue;
            }
            if (ins.op.Name == "ldsfld" && ins.operand.StartsWith("System.Decimal::", StringComparison.Ordinal))
            {
                value = ins.operand["System.Decimal::".Length..] switch
                {
                    "Zero" => 0m,
                    "One" => 1m,
                    "MinusOne" => -1m,
                    _ => (decimal?)null,
                };
                ints.Clear();
                continue;
            }
            if (ins.op.Name == "ldstr")
            {
                name = ins.operand;
                continue;
            }
            if (ins.op.Name == "newobj" && ins.operand.StartsWith(DynamicVarsNamespace, StringComparison.Ordinal))
            {
                result.Add(new
                {
                    type = ins.operand[DynamicVarsNamespace.Length..].Replace("::.ctor", ""),
                    name,
                    value = value ?? lastInt,
                });
                value = null;
                lastInt = null;
                name = null;
            }
            ints.Clear();
        }
        return result;
    }

    private static List<(OpCode op, string operand, string kind)> Decode(
        byte[] il,
        Dictionary<ushort, OpCode> opcodes,
        Names names,
        MetadataReader reader)
    {
        var result = new List<(OpCode, string, string)>();
        var offset = 0;
        while (offset < il.Length)
        {
            ushort code = il[offset++];
            if (code == 0xfe) code = (ushort)(0xfe00 | il[offset++]);
            var op = opcodes[code];
            var operand = "";
            var kind = "";
            switch (op.OperandType)
            {
                case OperandType.InlineNone:
                    break;
                case OperandType.ShortInlineI:
                case OperandType.ShortInlineBrTarget:
                case OperandType.ShortInlineVar:
                    operand = ((sbyte)il[offset]).ToString();
                    offset += 1;
                    break;
                case OperandType.InlineVar:
                    operand = BitConverter.ToUInt16(il, offset).ToString();
                    offset += 2;
                    break;
                case OperandType.InlineI:
                case OperandType.InlineBrTarget:
                    operand = BitConverter.ToInt32(il, offset).ToString();
                    offset += 4;
                    break;
                case OperandType.InlineI8:
                    operand = BitConverter.ToInt64(il, offset).ToString();
                    offset += 8;
                    break;
                case OperandType.ShortInlineR:
                    operand = BitConverter.ToSingle(il, offset).ToString("R");
                    offset += 4;
                    break;
                case OperandType.InlineR:
                    operand = BitConverter.ToDouble(il, offset).ToString("R");
                    offset += 8;
                    break;
                case OperandType.InlineSwitch:
                    var count = BitConverter.ToInt32(il, offset);
                    var targets = Enumerable.Range(0, count)
                        .Select(i => BitConverter.ToInt32(il, offset + 4 + 4 * i));
                    operand = string.Join(",", targets);
                    offset += 4 + 4 * count;
                    break;
                case OperandType.InlineString:
                    operand = reader.GetUserString(
                        MetadataTokens.UserStringHandle(BitConverter.ToInt32(il, offset) & 0xffffff));
                    kind = "string";
                    offset += 4;
                    break;
                case OperandType.InlineMethod:
                    operand = names.Entity(MetadataTokens.EntityHandle(BitConverter.ToInt32(il, offset)));
                    kind = "method";
                    offset += 4;
                    break;
                case OperandType.InlineField:
                    operand = names.Entity(MetadataTokens.EntityHandle(BitConverter.ToInt32(il, offset)));
                    kind = "field";
                    offset += 4;
                    break;
                case OperandType.InlineType:
                case OperandType.InlineTok:
                    operand = names.Entity(MetadataTokens.EntityHandle(BitConverter.ToInt32(il, offset)));
                    kind = "type";
                    offset += 4;
                    break;
                default:
                    operand = names.Entity(MetadataTokens.EntityHandle(BitConverter.ToInt32(il, offset)));
                    offset += 4;
                    break;
            }
            result.Add((op, operand, kind));
        }
        return result;
    }

    private sealed class Names : ISignatureTypeProvider<string, object?>
    {
        private readonly MetadataReader _reader;
        public Names(MetadataReader reader) => _reader = reader;

        public string Type(TypeDefinitionHandle handle)
        {
            var type = _reader.GetTypeDefinition(handle);
            var parent = type.GetDeclaringType();
            var prefix = parent.IsNil ? _reader.GetString(type.Namespace) : Type(parent);
            return prefix + "." + _reader.GetString(type.Name);
        }

        public string MethodKey(MethodDefinitionHandle handle)
        {
            var method = _reader.GetMethodDefinition(handle);
            var signature = method.DecodeSignature(this, null);
            return _reader.GetString(method.Name)
                + "(" + string.Join(",", signature.ParameterTypes) + ")" + signature.ReturnType;
        }

        public string Entity(EntityHandle handle)
        {
            switch (handle.Kind)
            {
                case HandleKind.TypeDefinition:
                    return Type((TypeDefinitionHandle)handle);
                case HandleKind.TypeReference:
                    return GetTypeFromReference(_reader, (TypeReferenceHandle)handle, 0);
                case HandleKind.TypeSpecification:
                    return _reader.GetTypeSpecification((TypeSpecificationHandle)handle).DecodeSignature(this, null);
                case HandleKind.MethodDefinition:
                    var method = _reader.GetMethodDefinition((MethodDefinitionHandle)handle);
                    return Type(method.GetDeclaringType()) + "::" + _reader.GetString(method.Name);
                case HandleKind.FieldDefinition:
                    var field = _reader.GetFieldDefinition((FieldDefinitionHandle)handle);
                    return Type(field.GetDeclaringType()) + "::" + _reader.GetString(field.Name);
                case HandleKind.MemberReference:
                    var member = _reader.GetMemberReference((MemberReferenceHandle)handle);
                    var owner = Entity(member.Parent);
                    var memberName = _reader.GetString(member.Name);
                    if (owner == "System.Decimal" && memberName == ".ctor")
                    {
                        var arity = member.DecodeMethodSignature(this, null).ParameterTypes.Length;
                        return $"{owner}::.ctor/{arity}";
                    }
                    return owner + "::" + memberName;
                case HandleKind.MethodSpecification:
                    var spec = _reader.GetMethodSpecification((MethodSpecificationHandle)handle);
                    var arguments = spec.DecodeSignature(this, null);
                    return Entity(spec.Method) + "<" + string.Join(",", arguments) + ">";
                default:
                    return handle.Kind.ToString();
            }
        }

        public string GetArrayType(string elementType, ArrayShape shape) => elementType + "[" + new string(',', shape.Rank - 1) + "]";
        public string GetByReferenceType(string elementType) => elementType + "&";
        public string GetFunctionPointerType(MethodSignature<string> signature) => "fnptr";
        public string GetGenericInstantiation(string genericType, ImmutableArray<string> typeArguments) => genericType + "<" + string.Join(",", typeArguments) + ">";
        public string GetGenericMethodParameter(object? genericContext, int index) => "!!" + index;
        public string GetGenericTypeParameter(object? genericContext, int index) => "!" + index;
        public string GetModifiedType(string modifier, string unmodifiedType, bool isRequired) => unmodifiedType;
        public string GetPinnedType(string elementType) => elementType;
        public string GetPointerType(string elementType) => elementType + "*";
        public string GetPrimitiveType(PrimitiveTypeCode typeCode) => typeCode.ToString();
        public string GetSZArrayType(string elementType) => elementType + "[]";
        public string GetTypeFromDefinition(MetadataReader reader, TypeDefinitionHandle handle, byte rawTypeKind) => Type(handle);
        public string GetTypeFromReference(MetadataReader reader, TypeReferenceHandle handle, byte rawTypeKind)
        {
            var reference = reader.GetTypeReference(handle);
            var scope = reference.ResolutionScope;
            var prefix = scope.Kind == HandleKind.TypeReference
                ? GetTypeFromReference(reader, (TypeReferenceHandle)scope, 0)
                : reader.GetString(reference.Namespace);
            return prefix + "." + reader.GetString(reference.Name);
        }
        public string GetTypeFromSpecification(MetadataReader reader, object? genericContext, TypeSpecificationHandle handle, byte rawTypeKind)
            => reader.GetTypeSpecification(handle).DecodeSignature(this, genericContext);
    }
}
"""


def extract_potions_from_dll(dll_path: Path) -> Dict[str, Any]:
    """Decode all MegaCrit.Sts2.Core.Models.Potions classes in one batch pass."""
    if not dll_path.is_file():
        raise FileNotFoundError(f"sts2.dll not found: {dll_path}")
    with tempfile.TemporaryDirectory() as tmp:
        cs_path = Path(tmp) / "PotionIlExtractor.cs"
        out_path = Path(tmp) / "potions_raw.json"
        ps_path = Path(tmp) / "run.ps1"
        cs_path.write_text(_CSHARP_EXTRACTOR, encoding="utf-8")
        ps_script = (
            "$ErrorActionPreference = 'Stop'\n"
            f"$code = Get-Content -Raw -LiteralPath '{cs_path}'\n"
            "Add-Type -TypeDefinition $code\n"
            f"[PotionIlExtractor]::Run('{dll_path}', '{out_path}')\n"
        )
        ps_path.write_text(ps_script, encoding="utf-8")
        proc = subprocess.run(
            ["pwsh", "-NoProfile", "-File", str(ps_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"PowerShell IL extraction failed (exit {proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


def format_compact_summary(raw: Dict[str, Any], knowledge_potions: Dict[str, Dict[str, Any]]) -> str:
    """Format a compact, lossless semantic IL summary of all potions for review."""
    enums = raw.get("enums", {})
    usage_enum = enums.get("MegaCrit.Sts2.Core.Entities.Potions.PotionUsage", {})
    rarity_enum = enums.get("MegaCrit.Sts2.Core.Entities.Potions.PotionRarity", {})
    target_enum = enums.get("MegaCrit.Sts2.Core.Entities.Cards.TargetType", {})
    mp_enum = enums.get("MegaCrit.Sts2.Core.Entities.Multiplayer.MultiplayerConstraint", {})

    def _const_int(il_list):
        if len(il_list) == 2 and il_list[1] == "ret":
            ins = il_list[0]
            if ins.startswith("ldc.i4."):
                tail = ins[len("ldc.i4."):]
                return -1 if tail == "m1" else (int(tail) if tail.isdigit() else None)
            if ins.startswith("ldc.i4.s ") or ins.startswith("ldc.i4 "):
                return int(ins.split(" ", 1)[1])
        return None

    lines = [
        f"assembly_sha256: {raw['assembly_sha256']}",
        "enums:",
    ]
    for name, mapping in enums.items():
        lines.append(f"  {name.split('.')[-1]}: {mapping}")

    lines.append(f"\n=== POTIONS ({len(raw['potions'])} classes) ===")
    noise_tokens = (
        "System.Runtime.CompilerServices.AsyncTaskMethodBuilder",
        "System.Runtime.CompilerServices.TaskAwaiter",
        "System.Threading.Tasks.Task",
        "MegaCrit.Sts2.Core.HoverTips.",
        "MegaCrit.Sts2.Core.Nodes.",
        "MegaCrit.Sts2.Core.Audio.",
        "MegaCrit.Sts2.Core.Helpers.Vfx",
        "MegaCrit.Sts2.Core.Helpers.GodotTreeExtensions",
        "Godot.",
        "<>t__builder",
        "<>1__state",
        "<>u__",
        "<>4__this",
        "AssertValidForTargetedPotion",
    )
    skip_ops = {
        "nop", "ldloc.0", "ldloc.1", "ldloc.2", "ldloc.3", "ldloc.s",
        "stloc.0", "stloc.1", "stloc.2", "stloc.3", "stloc.s",
        "ldloca.s", "ldloca", "ldarg.0", "ldarg.1", "ldarg.2", "ldarg.3", "ldarg.s",
        "pop", "dup", "leave.s", "leave", "endfinally", "initobj", "ret",
        "br", "br.s", "brtrue", "brtrue.s", "brfalse", "brfalse.s", "beq", "beq.s",
        "bne.un", "bne.un.s", "blt", "blt.s", "bgt", "bgt.s", "bge", "bge.s", "ble", "ble.s",
    }

    for p in raw["potions"]:
        cls = p["class_name"]
        eid = class_to_entity_id(cls)
        in_k = eid in knowledge_potions
        kinfo = knowledge_potions.get(eid) or {}
        usage_v = rarity_v = target_v = mp_v = None
        other_methods = []
        for m in p["methods"]:
            mname = m["method"]
            if mname.startswith("get_Usage("):
                iv = _const_int(m["il"])
                usage_v = usage_enum.get(str(iv), str(iv))
                continue
            if mname.startswith("get_Rarity("):
                iv = _const_int(m["il"])
                rarity_v = rarity_enum.get(str(iv), str(iv))
                continue
            if mname.startswith("get_TargetType("):
                iv = _const_int(m["il"])
                target_v = target_enum.get(str(iv), str(iv))
                continue
            if mname.startswith("get_MultiplayerConstraint("):
                iv = _const_int(m["il"])
                mp_v = mp_enum.get(str(iv), str(iv)) if mp_enum else str(iv)
                continue
            if any(
                skip in mname
                for skip in (
                    "get_ExtraHoverTips", "SetStateMachine", ".ctor()Void", ".cctor",
                    "get_IsFlammable", "get_CanonicalVars",
                )
            ):
                continue
            # Skip pure async wrapper stub on outer class (actual body is in <Method>d__N.MoveNext)
            if m["type"].endswith("." + cls) and any("AsyncTaskMethodBuilder::Start" in ins for ins in m["il"]):
                continue
            compact_il = []
            for ins in m["il"]:
                op = ins.split(" ", 1)[0]
                if op in skip_ops:
                    continue
                if any(tok in ins for tok in noise_tokens):
                    continue
                # Shorten verbose namespace prefixes for readability without losing class/member names
                short = (
                    ins.replace("MegaCrit.Sts2.Core.Models.", "M.")
                    .replace("MegaCrit.Sts2.Core.Commands.", "Cmd.")
                    .replace("MegaCrit.Sts2.Core.Localization.DynamicVars.", "DV.")
                    .replace("MegaCrit.Sts2.Core.Entities.", "E.")
                    .replace("MegaCrit.Sts2.Core.", "Core.")
                )
                compact_il.append(short)
            if compact_il:
                other_methods.append((m["type"].split(".")[-1], mname.split("(")[0], compact_il))

        mp_tag = f" MP={mp_v}" if mp_v is not None else ""
        lines.append(
            f"[{eid}] cls={cls} in_k={in_k} pool={kinfo.get('pool')} "
            f"usage={usage_v} target={target_v} rarity={rarity_v}{mp_tag} fp={p['fingerprint'][:12]}"
        )
        if p["canonical_vars"]:
            v_str = ", ".join(
                f"{v['type'].split('.')[-1].replace('Power>', '>')}({v['name'] or ''}:{v['value']})"
                for v in p["canonical_vars"]
            )
            lines.append(f"  vars: {v_str}")
        non_std_overrides = [
            o for o in p["overrides"]
            if o not in {"OnUse", "get_CanonicalVars", "get_Rarity", "get_TargetType", "get_Usage", "get_ExtraHoverTips"}
        ]
        if non_std_overrides:
            lines.append(f"  extra_overrides: {non_std_overrides}")
        for tname, mshort, il_lines in other_methods:
            lines.append(f"  {tname}.{mshort}: " + " ; ".join(il_lines))
    return "\n".join(lines) + "\n"


_USAGE_MAP = {
    "CombatOnly": "combat",
    "AnyTime": "anytime",
    "Automatic": "automatic",
}
_TARGET_MAP = {
    "None": "none",
    "Self": "self",
    "AnyEnemy": "any_enemy",
    "AllEnemies": "all_enemies",
    "RandomEnemy": "random_enemy",
    "AnyPlayer": "any_player",
    "AnyAlly": "any_ally",
    "AllAllies": "all_allies",
}

# 100% IL-verified structured effect specs for all 67 v0.113.1 potions.
# Every numeric value and power/command reference is cross-checked against
# the decoded IL of MegaCrit.Sts2.Core.Models.Potions.* in sts2.dll.
POTION_REVIEWED_SPECS: Dict[str, Dict[str, Any]] = {
    "AMBERGRIS": {
        "status": "converted",
        "effects": [
            {"kind": "heal_percent_max_hp", "percent": 50},
            {"kind": "combat_extra_turn", "amount": 1},
        ],
        "expect_calls": ["CreatureCmd::Heal", "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.ExtraTurnPower>"],
        "evidence": [
            "CanonicalVars: DynamicVar(HealPercent=50); Usage=AnyTime(2), TargetType=AnyPlayer(5), Rarity=Event(4)",
            "<OnUse>d__9: CreatureCmd.Heal(target, target.MaxHp * 50 / 100); if CombatManager.IsInProgress: PowerCmd.Apply<ExtraTurnPower>(target, 1)",
        ],
    },
    "ASHWATER": {
        "status": "converted",
        "effects": [{"kind": "exhaust_from_hand", "min_count": 0, "max_count": None}],
        "expect_calls": ["CardSelectCmd::FromHand", "CardCmd::Exhaust"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__9: CardSelectCmd.FromHand(0..999999999) then CardCmd.Exhaust on each chosen card",
        ],
    },
    "ATTACK_POTION": {
        "status": "converted",
        "effects": [{"kind": "discover_card", "pool": "character_attack", "choices": 3, "free_this_turn": True}],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardSelectCmd::FromChooseACardScreen", "CardModel::SetToFreeThisTurn"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__6: GetDistinctForCombat(CardType==Attack(1), 3), FromChooseACardScreen, SetToFreeThisTurn, AddGeneratedCardToCombat(Hand)",
        ],
    },
    "BEETLE_JUICE": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Shrink", "amount": 4, "damage_decrease_percent": 30, "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.ShrinkPower>"],
        "evidence": [
            "CanonicalVars: DynamicVar(DamageDecrease=30), RepeatVar(4); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Rare(3)",
            "<OnUse>d__9: PowerCmd.Apply<ShrinkPower>(target, 4); ShrinkPower.ModifyDamageMultiplicative multiplies powered attacks by (100-30)/100=0.7, decrements 1/turn",
        ],
    },
    "BLESSING_OF_THE_FORGE": {
        "status": "converted",
        "effects": [{"kind": "upgrade_hand", "scope": "combat"}],
        "expect_calls": ["CardCmd::Upgrade"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "OnUse: iterates Hand(2) pile; for each card where IsUpgradable -> CardCmd.Upgrade",
        ],
    },
    "BLOCK_POTION": {
        "status": "converted",
        "effects": [{"kind": "gain_block", "amount": 12, "unpowered": True}],
        "expect_calls": ["CreatureCmd::GainBlock"],
        "evidence": [
            "CanonicalVars: BlockVar(12, ValueProp.Unpowered=4); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: CreatureCmd.GainBlock(target, BlockVar(12))",
        ],
    },
    "BLOOD_POTION": {
        "status": "converted",
        "effects": [{"kind": "heal_percent_max_hp", "percent": 20}],
        "expect_calls": ["CreatureCmd::Heal"],
        "evidence": [
            "CanonicalVars: DynamicVar(HealPercent=20); Usage=AnyTime(2), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__9: CreatureCmd.Heal(target, target.MaxHp * 20 / 100)",
        ],
    },
    "BONE_BREW": {
        "status": "converted",
        "effects": [{"kind": "summon_osty", "amount": 15}],
        "expect_calls": ["OstyCmd::Summon"],
        "evidence": [
            "CanonicalVars: SummonVar(15); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: OstyCmd.Summon(choiceContext, target.Player, 15)",
        ],
    },
    "BOTTLED_POTENTIAL": {
        "status": "converted",
        "effects": [{"kind": "shuffle_hand_into_draw_and_draw", "draw_count": 5}],
        "expect_calls": ["CardPileCmd::Add", "CardPileCmd::Shuffle", "CardPileCmd::Draw"],
        "evidence": [
            "CanonicalVars: CardsVar(5); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__8: moves Hand(2) to Draw(1), CardPileCmd.Shuffle, CardPileCmd.Draw(5)",
        ],
    },
    "BOTTLED_SONG": {
        "status": "converted",
        "effects": [{
            "kind": "generate_cards",
            "pool": "melody_tags",
            "tags": ["Wah", "Cho", "Ki"],
            "count": 3,
            "free_this_turn": True,
            "upgraded": False,
        }],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardModel::SetToFreeThisTurn", "CardPileCmd::AddGeneratedCardsToCombat"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__6: loops 3 melody CardTags (Wah/Cho/Ki), picks 1 distinct unlocked card per tag, SetToFreeThisTurn, AddGeneratedCardsToCombat(Hand)",
        ],
    },
    "CLARITY": {
        "status": "converted",
        "effects": [
            {"kind": "draw_cards", "amount": 1},
            {"kind": "apply_power", "power": "Clarity", "amount": 3, "extra_draw_per_turn": 1, "target": "self"},
        ],
        "expect_calls": ["CardPileCmd::Draw", "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.ClarityPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<ClarityPower>(3), CardsVar(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__8: CardPileCmd.Draw(1), PowerCmd.Apply<ClarityPower>(3); ClarityPower adds +1 hand draw per turn and decrements 1 on AfterSideTurnStart",
        ],
    },
    "COLORLESS_POTION": {
        "status": "converted",
        "effects": [{"kind": "discover_card", "pool": "colorless", "choices": 3, "free_this_turn": True}],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardSelectCmd::FromChooseACardScreen", "CardModel::SetToFreeThisTurn"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__6: GetDistinctForCombat(ColorlessCardPool, 3), FromChooseACardScreen, SetToFreeThisTurn, AddGeneratedCardToCombat(Hand)",
        ],
    },
    "COSMIC_CONCOCTION": {
        "status": "converted",
        "effects": [{
            "kind": "generate_cards",
            "pool": "colorless",
            "count": 3,
            "upgraded": True,
            "free_this_turn": False,
        }],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardCmd::Upgrade", "CardPileCmd::AddGeneratedCardToCombat"],
        "evidence": [
            "CanonicalVars: CardsVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__8: GetDistinctForCombat(ColorlessCardPool, 3), CardCmd.Upgrade each, AddGeneratedCardToCombat(Hand)",
        ],
    },
    "CRYSTALLINE_EUPHORIA": {
        "status": "converted",
        "effects": [
            {"kind": "add_named_cards", "card": "JOY", "count": 3, "upgraded": False},
            {"kind": "fill_hand_with_card", "card": "SADNESS"},
        ],
        "expect_calls": ["ICombatState::CreateCard<MegaCrit.Sts2.Core.Models.Cards.Joy>", "ICombatState::CreateCard<MegaCrit.Sts2.Core.Models.Cards.Sadness>"],
        "evidence": [
            "CanonicalVars: CardsVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: creates 3 Joy (0-cost Exhaust: +1 Energy, Draw 1) to Hand, then fills MaxCardsInHand - handCount with Sadness (Unplayable Retain Status)",
        ],
    },
    "CUNNING_POTION": {
        "status": "converted",
        "effects": [{"kind": "add_named_cards", "card": "SHIV", "count": 3, "upgraded": True}],
        "expect_calls": ["Shiv::CreateInHand", "CardCmd::Upgrade"],
        "evidence": [
            "CanonicalVars: CardsVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: Shiv.CreateInHand(3), then CardCmd.Upgrade on each Shiv (6 damage each)",
        ],
    },
    "CURE_ALL": {
        "status": "converted",
        "effects": [
            {"kind": "gain_energy", "amount": 1},
            {"kind": "draw_cards", "amount": 2},
        ],
        "expect_calls": ["PlayerCmd::GainEnergy", "CardPileCmd::Draw"],
        "evidence": [
            "CanonicalVars: EnergyVar(1), CardsVar(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PlayerCmd.GainEnergy(1), CardPileCmd.Draw(2)",
        ],
    },
    "DEXTERITY_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Dexterity", "amount": 2, "duration": "combat", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.DexterityPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<DexterityPower>(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<DexterityPower>(target, 2)",
        ],
    },
    "DISTILLED_CHAOS": {
        "status": "converted",
        "effects": [{"kind": "autoplay_from_draw_pile", "count": 3}],
        "expect_calls": ["CardPileCmd::AutoPlayFromDrawPile"],
        "evidence": [
            "CanonicalVars: RepeatVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__8: CardPileCmd.AutoPlayFromDrawPile(choiceContext, target.Player, 3)",
        ],
    },
    "DROPLET_OF_PRECOGNITION": {
        "status": "converted",
        "effects": [{"kind": "tutor_card", "from_pile": "draw", "count": 1, "free_this_turn": False}],
        "expect_calls": ["CardSelectCmd::FromCombatPile", "CardPileCmd::Add"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__6: CardSelectCmd.FromCombatPile(Draw(1), count=1), CardPileCmd.Add to Hand(2)",
        ],
    },
    "DUPLICATOR": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Duplication", "amount": 1, "duration": "this_turn", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.DuplicationPower>"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__6: PowerCmd.Apply<DuplicationPower>(target, 1); DuplicationPower.ModifyCardPlayCount adds +1 play to next card this turn",
        ],
    },
    "ENERGY_POTION": {
        "status": "converted",
        "effects": [{"kind": "gain_energy", "amount": 2}],
        "expect_calls": ["PlayerCmd::GainEnergy"],
        "evidence": [
            "CanonicalVars: EnergyVar(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PlayerCmd.GainEnergy(2, target.Player)",
        ],
    },
    "ENTROPIC_BREW": {
        "status": "converted",
        "effects": [{
            "kind": "fill_random_potions",
            "pool": "out_of_combat",
            "rarity_odds": {"common": 0.65, "uncommon": 0.25, "rare": 0.10},
        }],
        "expect_calls": ["PotionFactory::CreateRandomPotionOutOfCombat", "PotionCmd::TryToProcure"],
        "evidence": [
            "Usage=AnyTime(2), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__6: loops while targetPlayer.HasOpenPotionSlots calling PotionFactory.CreateRandomPotionOutOfCombat (rarity odds 0.10 Rare / 0.25 Uncommon / 0.65 Common from shared+character pool)",
        ],
    },
    "ESSENCE_OF_DARKNESS": {
        "status": "converted",
        "effects": [{"kind": "channel_orb_per_slot", "orb": "DARK"}],
        "expect_calls": ["OrbQueue::get_Capacity", "OrbCmd::Channel<MegaCrit.Sts2.Core.Models.Orbs.DarkOrb>"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__8: loops i=0..OrbQueue.Capacity calling OrbCmd.Channel<DarkOrb>",
        ],
    },
    "EXPLOSIVE_AMPOULE": {
        "status": "converted",
        "effects": [{"kind": "deal_damage", "amount": 10, "target": "all_enemies", "unpowered": True}],
        "expect_calls": ["CreatureCmd::Damage"],
        "evidence": [
            "CanonicalVars: DamageVar(10); Usage=CombatOnly(1), TargetType=AllEnemies(3), Rarity=Common(1)",
            "<OnUse>d__8: CreatureCmd.Damage(HittableEnemies, 10)",
        ],
    },
    "FAIRY_IN_A_BOTTLE": {
        "status": "converted",
        "effects": [{"kind": "prevent_death_and_heal_percent", "percent": 30}],
        "expect_calls": ["CreatureCmd::Heal", "PotionModel::OnUseWrapper"],
        "evidence": [
            "Usage=Automatic(3), TargetType=Self(1), Rarity=Rare(3), CanBeGeneratedInCombat=false",
            "ShouldDie returns false for owner; <AfterPreventingDeath>d__10 calls OnUseWrapper; <OnUse>d__8 calls CreatureCmd.Heal(max(1, MaxHp * 0.3m))",
        ],
    },
    "FIRE_POTION": {
        "status": "converted",
        "effects": [{"kind": "deal_damage", "amount": 20, "target": "single_enemy", "unpowered": True}],
        "expect_calls": ["CreatureCmd::Damage"],
        "evidence": [
            "CanonicalVars: DamageVar(20); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Common(1)",
            "<OnUse>d__8: CreatureCmd.Damage(target, 20)",
        ],
    },
    "FLEX_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "TemporaryStrength", "amount": 5, "duration": "this_turn", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.FlexPotionPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<StrengthPower>(5); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<FlexPotionPower>(target, 5); FlexPotionPower inherits TemporaryStrengthPower (+5 Strength this turn)",
        ],
    },
    "FOCUS_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Focus", "amount": 2, "duration": "combat", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.FocusPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<FocusPower>(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<FocusPower>(target, 2)",
        ],
    },
    "FORTIFIER": {
        "status": "converted",
        "effects": [{"kind": "multiply_block", "add_multiplier": 2, "total_multiplier": 3}],
        "expect_calls": ["Creature::get_Block", "CreatureCmd::GainBlock"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__8: CreatureCmd.GainBlock(target, target.Block * 2, ValueProp.Unpowered=4) -> triples current Block",
        ],
    },
    "FOUL_POTION": {
        "status": "converted",
        "effects": [
            {"kind": "merchant_gain_gold", "amount": 100},
            {"kind": "combat_damage_all_creatures", "amount": 12, "unpowered": True},
        ],
        "expect_calls": ["CreatureCmd::Damage", "PlayerCmd::GainGold"],
        "evidence": [
            "CanonicalVars: DamageVar(12), GoldVar(100); Usage=AnyTime(2), TargetType=None(0), Rarity=Event(4)",
            "<OnUse>d__10: if in combat damages all non-pet creatures for 12; if in MerchantRoom gains 100 Gold; if FakeMerchant calls FoulPotionThrown",
        ],
    },
    "FRUIT_JUICE": {
        "status": "converted",
        "effects": [{"kind": "gain_max_hp", "amount": 5}],
        "expect_calls": ["CreatureCmd::GainMaxHp"],
        "evidence": [
            "CanonicalVars: MaxHpVar(5); Usage=AnyTime(2), TargetType=AnyPlayer(5), Rarity=Rare(3), CanBeGeneratedInCombat=false",
            "<OnUse>d__10: CreatureCmd.GainMaxHp(target, 5) (raises MaxHp by 5 and heals 5)",
        ],
    },
    "FYSH_OIL": {
        "status": "converted",
        "effects": [
            {"kind": "apply_power", "power": "Strength", "amount": 1, "duration": "combat", "target": "self"},
            {"kind": "apply_power", "power": "Dexterity", "amount": 1, "duration": "combat", "target": "self"},
        ],
        "expect_calls": [
            "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.StrengthPower>",
            "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.DexterityPower>",
        ],
        "evidence": [
            "CanonicalVars: PowerVar<StrengthPower>(1), PowerVar<DexterityPower>(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PowerCmd.Apply<StrengthPower>(1), PowerCmd.Apply<DexterityPower>(1)",
        ],
    },
    "GAMBLERS_BREW": {
        "status": "converted",
        "effects": [{"kind": "discard_and_draw_any"}],
        "expect_calls": ["CardSelectCmd::FromHandForDiscard", "CardCmd::DiscardAndDraw"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__6: CardSelectCmd.FromHandForDiscard(0..999999999), CardCmd.DiscardAndDraw(selected.Count)",
        ],
    },
    "GHOST_IN_A_JAR": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Intangible", "amount": 1, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.IntangiblePower>"],
        "evidence": [
            "CanonicalVars: PowerVar<IntangiblePower>(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: PowerCmd.Apply<IntangiblePower>(target, 1)",
        ],
    },
    "GIGANTIFICATION_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Gigantification", "amount": 1, "damage_multiplier": 3, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.GigantificationPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<GigantificationPower>(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__8: PowerCmd.Apply<GigantificationPower>(target, 1); GigantificationPower.ModifyDamageMultiplicative returns 3m for next powered Attack card",
        ],
    },
    "GLOWWATER_POTION": {
        "status": "converted",
        "effects": [{"kind": "exhaust_hand_and_draw", "draw_count": 10}],
        "expect_calls": ["CardCmd::Exhaust", "CardPileCmd::Draw"],
        "evidence": [
            "CanonicalVars: CardsVar(10); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Event(4)",
            "<OnUse>d__10: exhausts all cards in Hand(2), then CardPileCmd.Draw(10)",
        ],
    },
    "HEART_OF_IRON": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Plating", "amount": 7, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.PlatingPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<PlatingPower>(7); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PowerCmd.Apply<PlatingPower>(target, 7); PlatingPower grants Amount unpowered Block at turn end and decrements 1 each turn start",
        ],
    },
    "KINGS_COURAGE": {
        "status": "converted",
        "effects": [{"kind": "forge", "amount": 15}],
        "expect_calls": ["ForgeCmd::Forge"],
        "evidence": [
            "CanonicalVars: ForgeVar(15); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: ForgeCmd.Forge(15, target.Player)",
        ],
    },
    "LIQUID_BRONZE": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Thorns", "amount": 3, "duration": "combat", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.ThornsPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<ThornsPower>(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PowerCmd.Apply<ThornsPower>(target, 3)",
        ],
    },
    "LIQUID_MEMORIES": {
        "status": "converted",
        "effects": [{"kind": "tutor_card", "from_pile": "discard", "count": 1, "free_this_turn": True}],
        "expect_calls": ["CardSelectCmd::FromCombatPile", "CardModel::SetToFreeThisTurn", "CardPileCmd::Add"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__6: CardSelectCmd.FromCombatPile(Discard(3), count=1), SetToFreeThisTurn, CardPileCmd.Add to Hand(2)",
        ],
    },
    "LUCKY_TONIC": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Buffer", "amount": 1, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.BufferPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<BufferPower>(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: PowerCmd.Apply<BufferPower>(target, 1)",
        ],
    },
    "MAZALETHS_GIFT": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Ritual", "amount": 1, "duration": "combat", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.RitualPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<RitualPower>(1); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: PowerCmd.Apply<RitualPower>(target, 1); RitualPower grants +1 Strength at end of each turn",
        ],
    },
    "OROBIC_ACID": {
        "status": "converted",
        "effects": [{
            "kind": "generate_cards",
            "pool": "character_one_of_each_type",
            "types": ["Attack", "Skill", "Power"],
            "count": 3,
            "free_this_turn": True,
            "upgraded": False,
        }],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardModel::SetToFreeThisTurn", "CardPileCmd::AddGeneratedCardsToCombat"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__6: generates 1 Attack(1) + 1 Skill(2) + 1 Power(3) from character unlocked pool, SetToFreeThisTurn on all 3, AddGeneratedCardsToCombat(Hand)",
        ],
    },
    "POISON_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Poison", "amount": 6, "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.PoisonPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<PoisonPower>(6); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<PoisonPower>(target, 6)",
        ],
    },
    "POT_OF_GHOULS": {
        "status": "converted",
        "effects": [{"kind": "add_named_cards", "card": "SOUL", "count": 2, "upgraded": False}],
        "expect_calls": ["Soul::CreateInHand"],
        "evidence": [
            "CanonicalVars: CardsVar(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: Soul.CreateInHand(2) (each Soul is 0-cost Exhaust: Draw 2)",
        ],
    },
    "POTION_OF_BINDING": {
        "status": "converted",
        "effects": [
            {"kind": "apply_power", "power": "Weak", "amount": 1, "target": "all_enemies"},
            {"kind": "apply_power", "power": "Vulnerable", "amount": 1, "target": "all_enemies"},
        ],
        "expect_calls": [
            "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.WeakPower>",
            "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.VulnerablePower>",
        ],
        "evidence": [
            "CanonicalVars: PowerVar<VulnerablePower>(1), PowerVar<WeakPower>(1); Usage=CombatOnly(1), TargetType=AllEnemies(3), Rarity=Uncommon(2)",
            "<OnUse>d__10: applies WeakPower(1) and VulnerablePower(1) to all HittableEnemies",
        ],
    },
    "POTION_OF_CAPACITY": {
        "status": "converted",
        "effects": [{"kind": "add_orb_slots", "amount": 2}],
        "expect_calls": ["OrbCmd::AddSlots"],
        "evidence": [
            "CanonicalVars: RepeatVar(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__8: OrbCmd.AddSlots(target.Player, 2)",
        ],
    },
    "POTION_OF_DOOM": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Doom", "amount": 33, "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.DoomPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<DoomPower>(33); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<DoomPower>(target, 33)",
        ],
    },
    "POTION_SHAPED_ROCK": {
        "status": "converted",
        "effects": [{"kind": "deal_damage", "amount": 15, "target": "single_enemy", "unpowered": True}],
        "expect_calls": ["CreatureCmd::Damage"],
        "evidence": [
            "CanonicalVars: DamageVar(15); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Token(5)",
            "<OnUse>d__8: CreatureCmd.Damage(target, 15)",
        ],
    },
    "POWDERED_DEMISE": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Demise", "amount": 9, "duration": "combat", "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.DemisePower>"],
        "evidence": [
            "CanonicalVars: DynamicVar(Demise=9); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Uncommon(2)",
            "<OnUse>d__9: PowerCmd.Apply<DemisePower>(target, 9); DemisePower deals 9 Unblockable|Unpowered damage at end of every enemy turn without decrement",
        ],
    },
    "POWER_POTION": {
        "status": "converted",
        "effects": [{"kind": "discover_card", "pool": "character_power", "choices": 3, "free_this_turn": True}],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardSelectCmd::FromChooseACardScreen", "CardModel::SetToFreeThisTurn"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__6: GetDistinctForCombat(CardType==Power(3), 3), FromChooseACardScreen, SetToFreeThisTurn, AddGeneratedCardToCombat(Hand)",
        ],
    },
    "PRECISION_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Aim", "amount": 21, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.AimPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<AimPower>(21); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<AimPower>(target, 21) (+21 damage on next powered arrow attack)",
        ],
    },
    "RADIANT_TINCTURE": {
        "status": "converted",
        "effects": [
            {"kind": "gain_energy", "amount": 1},
            {"kind": "apply_power", "power": "Radiance", "amount": 3, "energy_per_turn": 1, "target": "self"},
        ],
        "expect_calls": ["PlayerCmd::GainEnergy", "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.RadiancePower>"],
        "evidence": [
            "CanonicalVars: EnergyVar(1), PowerVar<RadiancePower>(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PlayerCmd.GainEnergy(1), PowerCmd.Apply<RadiancePower>(3); RadiancePower grants +1 Energy on AfterEnergyReset and decrements 1",
        ],
    },
    "REGEN_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Regen", "amount": 5, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.RegenPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<RegenPower>(5); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2), CanBeGeneratedInCombat=false",
            "<OnUse>d__12: PowerCmd.Apply<RegenPower>(target, 5); RegenPower heals Amount at turn end and decrements 1 (5+4+3+2+1=15 HP)",
        ],
    },
    "SHACKLING_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "TemporaryStrengthLoss", "amount": 7, "duration": "this_turn", "target": "all_enemies"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.ShacklingPotionPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<StrengthPower>(7); Usage=CombatOnly(1), TargetType=AllEnemies(3), Rarity=Rare(3)",
            "<OnUse>d__10: PowerCmd.Apply<ShacklingPotionPower>(HittableEnemies, 7); ShacklingPotionPower inherits TemporaryStrengthPower with IsPositive=false (-7 Str this turn)",
        ],
    },
    "SHIP_IN_A_BOTTLE": {
        "status": "converted",
        "effects": [
            {"kind": "gain_block", "amount": 10, "unpowered": True},
            {"kind": "apply_power", "power": "BlockNextTurn", "amount": 10, "target": "self"},
        ],
        "expect_calls": ["CreatureCmd::GainBlock", "PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.BlockNextTurnPower>"],
        "evidence": [
            "CanonicalVars: BlockVar(10); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__10: CreatureCmd.GainBlock(10), PowerCmd.Apply<BlockNextTurnPower>(10)",
        ],
    },
    "SKILL_POTION": {
        "status": "converted",
        "effects": [{"kind": "discover_card", "pool": "character_skill", "choices": 3, "free_this_turn": True}],
        "expect_calls": ["CardFactory::GetDistinctForCombat", "CardSelectCmd::FromChooseACardScreen", "CardModel::SetToFreeThisTurn"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__6: GetDistinctForCombat(CardType==Skill(2), 3), FromChooseACardScreen, SetToFreeThisTurn, AddGeneratedCardToCombat(Hand)",
        ],
    },
    "SNECKO_OIL": {
        "status": "converted",
        "effects": [
            {"kind": "draw_cards", "amount": 7},
            {"kind": "randomize_hand_costs", "min_cost": 0, "max_cost": 3},
        ],
        "expect_calls": ["CardPileCmd::Draw", "CardEnergyCost::SetThisTurnOrUntilPlayed"],
        "evidence": [
            "CanonicalVars: CardsVar(7); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "<OnUse>d__12: CardPileCmd.Draw(7), then for every non-X card in Hand sets energy cost to Rng.NextInt(4) (uniform 0..3)",
        ],
    },
    "SOLDIERS_STEW": {
        "status": "converted",
        "effects": [{"kind": "add_replay_to_tagged_cards", "tag": "Strike", "amount": 1}],
        "expect_calls": ["CardModel::set_BaseReplayCount"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Rare(3)",
            "OnUse: filters PlayerCombatState.AllCards by CardTag.Strike(1) and increments BaseReplayCount += 1 for the combat",
        ],
    },
    "SPEED_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "TemporaryDexterity", "amount": 5, "duration": "this_turn", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.SpeedPotionPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<DexterityPower>(5); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<SpeedPotionPower>(target, 5); SpeedPotionPower inherits TemporaryDexterityPower (+5 Dexterity this turn)",
        ],
    },
    "STABLE_SERUM": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "RetainHand", "amount": 2, "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.RetainHandPower>"],
        "evidence": [
            "CanonicalVars: RepeatVar(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__10: PowerCmd.Apply<RetainHandPower>(target, 2)",
        ],
    },
    "STAR_POTION": {
        "status": "converted",
        "effects": [{"kind": "gain_stars", "amount": 3}],
        "expect_calls": ["PlayerCmd::GainStars"],
        "evidence": [
            "CanonicalVars: StarsVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__8: PlayerCmd.GainStars(3, target.Player)",
        ],
    },
    "STRENGTH_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Strength", "amount": 2, "duration": "combat", "target": "self"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.StrengthPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<StrengthPower>(2); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<StrengthPower>(target, 2)",
        ],
    },
    "SWIFT_POTION": {
        "status": "converted",
        "effects": [{"kind": "draw_cards", "amount": 3}],
        "expect_calls": ["CardPileCmd::Draw"],
        "evidence": [
            "CanonicalVars: CardsVar(3); Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Common(1)",
            "<OnUse>d__8: CardPileCmd.Draw(3)",
        ],
    },
    "TOUCH_OF_INSANITY": {
        "status": "converted",
        "effects": [{"kind": "set_hand_card_free_this_combat", "count": 1}],
        "expect_calls": ["CardSelectCmd::FromHand", "CardModel::SetToFreeThisCombat"],
        "evidence": [
            "Usage=CombatOnly(1), TargetType=AnyPlayer(5), Rarity=Uncommon(2)",
            "<OnUse>d__6: CardSelectCmd.FromHand(1, filter=CostsEnergyOrStars), CardModel.SetToFreeThisCombat",
        ],
    },
    "VULNERABLE_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Vulnerable", "amount": 3, "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.VulnerablePower>"],
        "evidence": [
            "CanonicalVars: PowerVar<VulnerablePower>(3); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<VulnerablePower>(target, 3)",
        ],
    },
    "WEAK_POTION": {
        "status": "converted",
        "effects": [{"kind": "apply_power", "power": "Weak", "amount": 3, "target": "enemy"}],
        "expect_calls": ["PowerCmd::Apply<MegaCrit.Sts2.Core.Models.Powers.WeakPower>"],
        "evidence": [
            "CanonicalVars: PowerVar<WeakPower>(3); Usage=CombatOnly(1), TargetType=AnyEnemy(2), Rarity=Common(1)",
            "<OnUse>d__10: PowerCmd.Apply<WeakPower>(target, 3)",
        ],
    },
}


def _const_int_from_il(il_list):
    if len(il_list) == 2 and il_list[1] == "ret":
        ins = il_list[0]
        if ins.startswith("ldc.i4."):
            tail = ins[len("ldc.i4."):]
            return -1 if tail == "m1" else (int(tail) if tail.isdigit() else None)
        if ins.startswith("ldc.i4.s ") or ins.startswith("ldc.i4 "):
            return int(ins.split(" ", 1)[1])
    return None


def build_potion_facts(raw: Dict[str, Any], knowledge_potions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Assemble and IL-verify data/assembly/potion_facts.json from sts2.dll extraction."""
    enums = raw.get("enums", {})
    usage_enum = enums.get("MegaCrit.Sts2.Core.Entities.Potions.PotionUsage", {})
    rarity_enum = enums.get("MegaCrit.Sts2.Core.Entities.Potions.PotionRarity", {})
    target_enum = enums.get("MegaCrit.Sts2.Core.Entities.Cards.TargetType", {})

    by_id = {class_to_entity_id(p["class_name"]): p for p in raw["potions"] if not p["is_abstract"]}
    missing_specs = sorted(set(knowledge_potions) - set(POTION_REVIEWED_SPECS))
    if missing_specs:
        raise ValueError(f"Missing reviewed potion specs: {missing_specs}")

    potions_out: Dict[str, Any] = {}
    for pid in sorted(knowledge_potions):
        dll_entry = by_id.get(pid)
        if dll_entry is None:
            raise ValueError(f"Knowledge potion not found in sts2.dll: {pid}")
        spec = POTION_REVIEWED_SPECS[pid]
        kinfo = knowledge_potions[pid]

        # Verify expected IL calls exist in the actual decoded class methods
        all_calls = set(dll_entry.get("calls", []))
        for req_call in spec.get("expect_calls", []):
            if not any(req_call in call for call in all_calls):
                raise ValueError(f"{pid}: expected IL call {req_call!r} not found in {sorted(all_calls)}")

        usage_raw = rarity_raw = target_raw = None
        can_gen = True
        for m in dll_entry["methods"]:
            mname = m["method"]
            if mname.startswith("get_Usage("):
                usage_raw = usage_enum.get(str(_const_int_from_il(m["il"])))
            elif mname.startswith("get_Rarity("):
                rarity_raw = rarity_enum.get(str(_const_int_from_il(m["il"])))
            elif mname.startswith("get_TargetType("):
                target_raw = target_enum.get(str(_const_int_from_il(m["il"])))
            elif mname.startswith("get_CanBeGeneratedInCombat("):
                can_gen = bool(_const_int_from_il(m["il"]))

        usage = _USAGE_MAP.get(str(usage_raw))
        target = _TARGET_MAP.get(str(target_raw))
        rarity = str(rarity_raw or kinfo.get("rarity_key") or "unknown").lower()
        if usage is None or target is None:
            raise ValueError(f"{pid}: unexpected usage={usage_raw} or target={target_raw}")

        potions_out[pid] = {
            "class_name": dll_entry["class_name"],
            "fingerprint": dll_entry["fingerprint"],
            "raw_il_sha256": dll_entry["raw_il_sha256"],
            "status": spec["status"],
            "usage": usage,
            "target": target,
            "rarity": rarity,
            "pool": str(kinfo.get("pool") or "shared").lower(),
            "can_be_generated_in_combat": can_gen,
            "multiplayer_only": False,
            "canonical_vars": dll_entry["canonical_vars"],
            "effects": spec["effects"],
            "evidence": spec["evidence"],
        }

    manifest_path = ROOT / "packaging" / "compatibility.json"
    game_version = "0.114.0"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        game_version = str((manifest.get("game") or {}).get("version") or game_version)
    return {
        "schema_version": 1,
        "game_version": game_version,
        "assembly_sha256": raw["assembly_sha256"],
        "potion_count": len(potions_out),
        "potions": potions_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch extract STS2 potion IL and fingerprints.")
    parser.add_argument("--dll", type=Path, default=DEFAULT_DLL)
    parser.add_argument("--raw-out", type=Path, default=None, help="Write full raw JSON dump.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Write compact IL review dump.")
    parser.add_argument("--build-facts", type=Path, default=None, help="Generate IL-verified potion_facts.json.")
    parser.add_argument("--verify-facts", type=Path, default=None, help="Verify fingerprints in potion_facts.json against sts2.dll.")
    args = parser.parse_args()

    knowledge = json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8"))
    k_potions = {str(p["id"]).upper(): p for p in knowledge.get("potions", [])}

    raw = extract_potions_from_dll(args.dll)
    by_id = {class_to_entity_id(p["class_name"]): p for p in raw["potions"] if not p["is_abstract"]}

    missing_in_dll = sorted(set(k_potions) - set(by_id))
    extra_in_dll = sorted(set(by_id) - set(k_potions))
    print(
        f"assembly_sha256={raw['assembly_sha256']} dll_potions={len(by_id)} "
        f"knowledge_potions={len(k_potions)} missing_in_dll={missing_in_dll} extra_in_dll={extra_in_dll}"
    )

    if args.raw_out is not None:
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(format_compact_summary(raw, k_potions), encoding="utf-8")

    if args.build_facts is not None:
        facts_doc = build_potion_facts(raw, k_potions)
        args.build_facts.parent.mkdir(parents=True, exist_ok=True)
        args.build_facts.write_text(json.dumps(facts_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {facts_doc['potion_count']} IL-verified potion facts to {args.build_facts}")

    if args.verify_facts is not None:
        facts_doc = json.loads(args.verify_facts.read_text(encoding="utf-8"))
        if facts_doc.get("assembly_sha256") != raw["assembly_sha256"]:
            print(
                f"ERROR: assembly_sha256 mismatch: facts={facts_doc.get('assembly_sha256')} dll={raw['assembly_sha256']}",
                file=sys.stderr,
            )
            return 1
        facts_potions = facts_doc.get("potions") or {}
        mismatches = []
        for pid in sorted(k_potions):
            fact = facts_potions.get(pid)
            dll_entry = by_id.get(pid)
            if fact is None:
                mismatches.append(f"missing_fact:{pid}")
            elif dll_entry is None:
                mismatches.append(f"missing_dll:{pid}")
            elif fact.get("fingerprint") != dll_entry["fingerprint"]:
                mismatches.append(f"fingerprint_mismatch:{pid}")
            elif fact.get("raw_il_sha256") != dll_entry["raw_il_sha256"]:
                mismatches.append(f"raw_il_sha256_mismatch:{pid}")
            elif fact.get("class_name") != dll_entry["class_name"]:
                mismatches.append(f"class_name_mismatch:{pid}")
        if mismatches:
            print(f"ERROR: verification failed ({len(mismatches)}): {mismatches[:10]}", file=sys.stderr)
            return 1
        print(f"VERIFIED: all {len(k_potions)} potions match sts2.dll fingerprints and class names.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
